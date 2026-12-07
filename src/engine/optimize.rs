use crate::engine::graph::{AttributeValue, Graph, Node};
use crate::tensor::Tensor;
use std::collections::{HashMap, HashSet};

/// Run all graph optimization passes in sequence and prune dead weights.
pub(crate) fn optimize_graph(graph: &mut Graph, weights: &mut HashMap<String, Tensor>) {
    let nodes = std::mem::take(&mut graph.nodes);

    // Pass 1: Identity elimination
    let nodes = eliminate_identities(nodes, &mut graph.outputs);

    // Pass 2: Conv / ConvTranspose / MatMul + Add(bias) folding
    let nodes = fold_bias_adds(nodes, &graph.outputs, weights);

    // Pass 2.5: BatchNormalization folding into Conv
    let nodes = fold_batch_norms(nodes, &graph.outputs, weights);

    // Pass 3: GELU subgraph fusion
    let nodes = fuse_gelus(nodes, &graph.outputs, weights);

    // Pass 3.5: LayerNorm subgraph fusion
    let nodes = fuse_layernorms(nodes, &graph.outputs, weights);

    // Pass 3.7: HardSwish fusion
    let nodes = fuse_hardswishes(nodes, &graph.outputs);

    // Pass 4: Conv / ConvTranspose + Activation fusion
    let nodes = fuse_conv_activations(nodes, &graph.outputs);

    // Pass 4.5: Conv1x1 (act=None) + Residual Add fusion
    let nodes = fuse_conv_residual_adds(nodes, &graph.outputs, weights);

    // Pass 5: Fold Transpose([..., -1, -2]) into MatMul(A, B^T)
    let nodes = fold_transpose_matmuls(nodes, &graph.outputs);

    // Pass 6: Fold Concat(axis=1) into Conv2d
    let nodes = fold_concat_convs(nodes, &graph.outputs, weights);

    graph.nodes = nodes;
    prune_unused_weights(graph, weights);
}

/// Count how many times each tensor name is read across node inputs and graph outputs.
pub(crate) fn compute_usage_counts(nodes: &[Node], outputs: &[String]) -> HashMap<String, usize> {
    let mut usage: HashMap<String, usize> = HashMap::with_capacity(nodes.len() * 2);
    for n in nodes {
        for inp in &n.inputs {
            *usage.entry(inp.clone()).or_insert(0) += 1;
        }
    }
    for out in outputs {
        *usage.entry(out.clone()).or_insert(0) += 1;
    }
    usage
}

fn eliminate_identities(nodes: Vec<Node>, outputs: &mut [String]) -> Vec<Node> {
    let mut identities: HashMap<String, String> = HashMap::new();
    let mut non_identities = Vec::with_capacity(nodes.len());

    for n in nodes {
        if n.op == "Identity" {
            let mut src = n.inputs[0].clone();
            while let Some(prev) = identities.get(&src) {
                src = prev.clone();
            }
            identities.insert(n.outputs[0].clone(), src);
        } else {
            non_identities.push(n);
        }
    }

    if identities.is_empty() {
        return non_identities;
    }

    for n in &mut non_identities {
        for inp in &mut n.inputs {
            if let Some(src) = identities.get(inp) {
                *inp = src.clone();
            }
        }
    }

    for out in outputs {
        if let Some(src) = identities.get(out) {
            *out = src.clone();
        }
    }

    non_identities
}

fn fold_bias_adds(
    nodes: Vec<Node>,
    outputs: &[String],
    weights: &HashMap<String, Tensor>,
) -> Vec<Node> {
    let usage = compute_usage_counts(&nodes, outputs);
    let mut producer_indices: HashMap<String, usize> = HashMap::new();
    let mut fused_nodes: Vec<Node> = Vec::with_capacity(nodes.len());

    for n in nodes {
        if n.op == "Add" && n.inputs.len() == 2 {
            let in0 = &n.inputs[0];
            let in1 = &n.inputs[1];
            let matched = if let Some(&idx) = producer_indices.get(in0)
                && weights.contains_key(in1)
                && usage.get(in0) == Some(&1)
            {
                Some((idx, in1.clone()))
            } else if let Some(&idx) = producer_indices.get(in1)
                && weights.contains_key(in0)
                && usage.get(in1) == Some(&1)
            {
                Some((idx, in0.clone()))
            } else {
                None
            };

            if let Some((idx, bias_name)) = matched {
                fused_nodes[idx].inputs.push(bias_name);
                fused_nodes[idx].outputs[0] = n.outputs[0].clone();
                continue;
            }
        }

        if matches!(n.op.as_str(), "Conv" | "ConvTranspose" | "MatMul") && n.inputs.len() == 2 {
            producer_indices.insert(n.outputs[0].clone(), fused_nodes.len());
        }

        fused_nodes.push(n);
    }

    fused_nodes
}

fn fold_batch_norms(
    nodes: Vec<Node>,
    outputs: &[String],
    weights: &mut HashMap<String, Tensor>,
) -> Vec<Node> {
    let usage = compute_usage_counts(&nodes, outputs);
    let mut bn_folded_nodes: Vec<Node> = Vec::with_capacity(nodes.len());
    let mut produced_at: HashMap<String, usize> = HashMap::new();

    for n in nodes {
        if n.op == "BatchNormalization" && n.inputs.len() >= 5 {
            let x_name = &n.inputs[0];
            if usage.get(x_name) == Some(&1)
                && let Some(&conv_idx) = produced_at.get(x_name)
                && bn_folded_nodes[conv_idx].op == "Conv"
                && let Some((w_key, b_key)) =
                    fold_batch_norm_into_conv(&bn_folded_nodes[conv_idx], &n, weights)
            {
                let conv = &mut bn_folded_nodes[conv_idx];
                // Keep only the activation input `x`, then install the folded
                // weight and bias. Truncating to 2 would keep the original weight
                // as `inputs[1]` and place the folded weight into the bias slot.
                conv.inputs.truncate(1);
                conv.inputs.push(w_key);
                conv.inputs.push(b_key);
                conv.outputs[0] = n.outputs[0].clone();
                continue;
            }
        }

        for o in &n.outputs {
            produced_at.insert(o.clone(), bn_folded_nodes.len());
        }
        bn_folded_nodes.push(n);
    }

    bn_folded_nodes
}

fn fuse_gelus(
    nodes: Vec<Node>,
    outputs: &[String],
    weights: &HashMap<String, Tensor>,
) -> Vec<Node> {
    let usage = compute_usage_counts(&nodes, outputs);
    let mut fused = Vec::with_capacity(nodes.len());
    let mut i = 0;
    while i < nodes.len() {
        if let Some(node) = try_fuse_gelu(&nodes[i..], i, weights, &usage) {
            fused.push(node);
            i += 5;
        } else {
            fused.push(nodes[i].clone());
            i += 1;
        }
    }
    fused
}

fn fuse_layernorms(
    nodes: Vec<Node>,
    outputs: &[String],
    weights: &HashMap<String, Tensor>,
) -> Vec<Node> {
    let usage = compute_usage_counts(&nodes, outputs);
    let mut fused = Vec::with_capacity(nodes.len());
    let mut i = 0;
    while i < nodes.len() {
        if let Some(node) = try_fuse_layernorm(&nodes[i..], i, weights, &usage) {
            fused.push(node);
            i += 9;
        } else {
            fused.push(nodes[i].clone());
            i += 1;
        }
    }
    fused
}

fn fuse_hardswishes(nodes: Vec<Node>, outputs: &[String]) -> Vec<Node> {
    let usage = compute_usage_counts(&nodes, outputs);
    let mut fused = Vec::with_capacity(nodes.len());
    let mut i = 0;
    while i < nodes.len() {
        if i + 1 < nodes.len()
            && let Some(node) = try_fuse_hardswish(&nodes[i], &nodes[i + 1], i, &usage)
        {
            fused.push(node);
            i += 2;
        } else {
            fused.push(nodes[i].clone());
            i += 1;
        }
    }
    fused
}

fn fuse_conv_activations(nodes: Vec<Node>, outputs: &[String]) -> Vec<Node> {
    let usage = compute_usage_counts(&nodes, outputs);
    let mut producer_indices: HashMap<String, usize> = HashMap::new();
    let mut act_fused_nodes: Vec<Node> = Vec::with_capacity(nodes.len());

    for n in nodes {
        if matches!(n.op.as_str(), "Relu" | "HardSigmoid" | "HardSwish" | "Gelu")
            && n.inputs.len() == 1
        {
            let in0 = &n.inputs[0];
            if let Some(&conv_idx) = producer_indices.get(in0)
                && usage.get(in0) == Some(&1)
            {
                let conv_node = &mut act_fused_nodes[conv_idx];
                conv_node
                    .attrs
                    .insert("activation".to_string(), AttributeValue::String(n.op.clone()));
                if n.op == "HardSigmoid" {
                    if let Some(alpha) = n.attrs.get("alpha") {
                        conv_node.attrs.insert("alpha".to_string(), alpha.clone());
                    }
                    if let Some(beta) = n.attrs.get("beta") {
                        conv_node.attrs.insert("beta".to_string(), beta.clone());
                    }
                }
                conv_node.outputs[0] = n.outputs[0].clone();
                continue;
            }
        }

        if matches!(n.op.as_str(), "Conv" | "ConvTranspose") {
            producer_indices.insert(n.outputs[0].clone(), act_fused_nodes.len());
        }

        act_fused_nodes.push(n);
    }

    act_fused_nodes
}

fn fuse_conv_residual_adds(
    nodes: Vec<Node>,
    outputs: &[String],
    weights: &HashMap<String, Tensor>,
) -> Vec<Node> {
    let usage = compute_usage_counts(&nodes, outputs);

    let mut candidate_convs: HashMap<String, usize> = HashMap::new();
    for (idx, n) in nodes.iter().enumerate() {
        if n.op == "Conv"
            && n.inputs.len() >= 2
            && n.outputs.len() == 1
            && usage.get(&n.outputs[0]) == Some(&1)
        {
            let act_none = n
                .attrs
                .get("activation")
                .and_then(|a| a.as_str())
                .is_none_or(|s| s == "None");
            let group_ok = n.attrs.get("group").and_then(|a| a.as_i64()).unwrap_or(1) == 1;
            let strides_ok = n
                .attrs
                .get("strides")
                .and_then(|a| a.as_usize_vec())
                .is_none_or(|v| v == [1, 1]);
            let dilations_ok = n
                .attrs
                .get("dilations")
                .and_then(|a| a.as_usize_vec())
                .is_none_or(|v| v == [1, 1]);
            let not_same_upper = n
                .attrs
                .get("auto_pad")
                .and_then(|a| a.as_str())
                .is_none_or(|s| s != "SAME_UPPER");
            let pads_ok = n
                .attrs
                .get("pads")
                .and_then(|a| a.as_usize_vec())
                .is_none_or(|v| v == [0, 0, 0, 0]);
            let is_1x1_w = weights
                .get(&n.inputs[1])
                .is_some_and(|w| w.ndim() == 4 && w.shape()[2] == 1 && w.shape()[3] == 1);

            if act_none
                && group_ok
                && strides_ok
                && dilations_ok
                && not_same_upper
                && pads_ok
                && is_1x1_w
            {
                candidate_convs.insert(n.outputs[0].clone(), idx);
            }
        }
    }

    if candidate_convs.is_empty() {
        return nodes;
    }

    let mut removed = vec![false; nodes.len()];
    let mut replacements: Vec<Option<Node>> = vec![None; nodes.len()];

    for (add_idx, n) in nodes.iter().enumerate() {
        if n.op == "Add" && n.inputs.len() == 2 && n.outputs.len() == 1 {
            let pairs = [(&n.inputs[0], &n.inputs[1]), (&n.inputs[1], &n.inputs[0])];
            for &(conv_out, res_name) in &pairs {
                if let Some(&conv_idx) = candidate_convs.get(conv_out)
                    && !removed[conv_idx]
                    && !weights.contains_key(res_name)
                    && res_name != &nodes[conv_idx].inputs[0]
                {
                    let mut fused = nodes[conv_idx].clone();
                    fused.outputs[0] = n.outputs[0].clone();
                    fused.attrs.insert(
                        "residual_input".to_string(),
                        AttributeValue::String(res_name.clone()),
                    );
                    removed[conv_idx] = true;
                    replacements[add_idx] = Some(fused);
                    break;
                }
            }
        }
    }

    if replacements.iter().all(Option::is_none) {
        return nodes;
    }

    let mut out_nodes = Vec::with_capacity(nodes.len());
    for (idx, n) in nodes.into_iter().enumerate() {
        if removed[idx] {
            continue;
        }
        if let Some(rep) = replacements[idx].take() {
            out_nodes.push(rep);
        } else {
            out_nodes.push(n);
        }
    }
    out_nodes
}

fn fold_transpose_matmuls(nodes: Vec<Node>, outputs: &[String]) -> Vec<Node> {
    let usage = compute_usage_counts(&nodes, outputs);

    let is_last_two_swap = |perm: &[usize]| -> bool {
        let d = perm.len();
        d >= 2
            && perm[d - 2] == d - 1
            && perm[d - 1] == d - 2
            && (0..d - 2).all(|i| perm[i] == i)
    };

    let mut transposes_to_fold: HashMap<String, String> = HashMap::new();
    for n in &nodes {
        if n.op == "Transpose" && n.inputs.len() == 1 && n.outputs.len() == 1 {
            let out_name = &n.outputs[0];
            if usage.get(out_name) == Some(&1)
                && let Some(perm) = n.attrs.get("perm").and_then(|a| a.as_usize_vec())
                && is_last_two_swap(&perm)
            {
                transposes_to_fold.insert(out_name.clone(), n.inputs[0].clone());
            }
        }
    }

    let mut folded_transposes: HashSet<String> = HashSet::new();
    for n in &nodes {
        if n.op == "MatMul" && n.inputs.len() >= 2 && transposes_to_fold.contains_key(&n.inputs[1]) {
            folded_transposes.insert(n.inputs[1].clone());
        }
    }

    if folded_transposes.is_empty() {
        return nodes;
    }

    let mut final_nodes: Vec<Node> = Vec::with_capacity(nodes.len());
    for mut n in nodes {
        if n.op == "Transpose"
            && n.outputs.len() == 1
            && folded_transposes.contains(&n.outputs[0])
        {
            continue;
        }
        if n.op == "MatMul" && n.inputs.len() >= 2 && folded_transposes.contains(&n.inputs[1]) {
            let orig_in1 = n.inputs[1].clone();
            let actual_src = transposes_to_fold.get(&orig_in1).unwrap().clone();
            n.inputs[1] = actual_src;
            n.attrs
                .insert("transposed_b".to_string(), AttributeValue::Int(1));
        }
        final_nodes.push(n);
    }

    final_nodes
}

fn fold_concat_convs(
    nodes: Vec<Node>,
    outputs: &[String],
    weights: &HashMap<String, Tensor>,
) -> Vec<Node> {
    let usage = compute_usage_counts(&nodes, outputs);

    let mut concats_to_fold: HashMap<String, Vec<String>> = HashMap::new();
    for n in &nodes {
        if n.op == "Concat" && n.inputs.len() >= 2 && n.outputs.len() == 1 {
            let axis = n.attrs.get("axis").and_then(|a| a.as_i64()).unwrap_or(1);
            if axis == 1 && usage.get(&n.outputs[0]) == Some(&1) {
                concats_to_fold.insert(n.outputs[0].clone(), n.inputs.clone());
            }
        }
    }

    let mut folded_concats: HashSet<String> = HashSet::new();
    for n in &nodes {
        if n.op == "Conv" && n.inputs.len() >= 2 {
            let in0 = &n.inputs[0];
            if concats_to_fold.contains_key(in0) {
                let group = n.attrs.get("group").and_then(|a| a.as_i64()).unwrap_or(1);
                if group == 1 {
                    let w_name = &n.inputs[1];
                    let is_1x1 = weights
                        .get(w_name)
                        .is_some_and(|w| w.ndim() == 4 && w.shape()[2] == 1 && w.shape()[3] == 1);
                    if !is_1x1 {
                        folded_concats.insert(in0.clone());
                    }
                }
            }
        }
    }

    if folded_concats.is_empty() {
        return nodes;
    }

    let mut out_nodes: Vec<Node> = Vec::with_capacity(nodes.len());
    for mut n in nodes {
        if n.op == "Concat" && n.outputs.len() == 1 && folded_concats.contains(&n.outputs[0]) {
            continue;
        }
        if n.op == "Conv" && n.inputs.len() >= 2 && folded_concats.contains(&n.inputs[0]) {
            let concat_inps = concats_to_fold.get(&n.inputs[0]).unwrap().clone();
            n.attrs.insert(
                "concat_inputs".to_string(),
                AttributeValue::Strings(concat_inps),
            );
        }
        out_nodes.push(n);
    }

    out_nodes
}

/// Drop constant tensors from `weights` that are no longer referenced by any node
/// or graph output after optimization passes (e.g. folded BN parameters or fused scalar constants).
fn prune_unused_weights(graph: &Graph, weights: &mut HashMap<String, Tensor>) {
    let mut referenced: HashSet<&str> = HashSet::new();
    for node in &graph.nodes {
        for inp in &node.inputs {
            referenced.insert(inp.as_str());
        }
        if let Some(concat_inps) = node.attrs.get("concat_inputs").and_then(|a| a.as_strings()) {
            for inp in concat_inps {
                referenced.insert(inp.as_str());
            }
        }
    }
    for out in &graph.outputs {
        referenced.insert(out.as_str());
    }
    weights.retain(|name, _| referenced.contains(name.as_str()));
}

// ---------------------------------------------------------------------------
// Graph-fusion helpers
// ---------------------------------------------------------------------------

/// `sqrt(2)` as stored by the Paddle/ONNX exporter in PP-OCR GELU sub-graphs.
const GELU_SQRT2: f32 = std::f32::consts::SQRT_2;

/// Relative tolerance used when matching a graph constant against an expected value.
const CONST_RTOL: f32 = 1e-5;

/// Returns `true` when `name` is a constant tensor (present in `weights`) whose first
/// element is within [`CONST_RTOL`] of `expected`.
fn is_scalar_const(weights: &HashMap<String, Tensor>, name: &str, expected: f32) -> bool {
    weights
        .get(name)
        .and_then(|t| t.as_slice().first().copied())
        .map(|v| (v - expected).abs() <= CONST_RTOL * expected.abs().max(1.0))
        .unwrap_or(false)
}

/// Returns the single element of `inputs` that is not equal to `exclude`.
fn other_operand<'a>(inputs: &'a [String], exclude: &str) -> Option<&'a String> {
    let mut found: Option<&String> = None;
    for inp in inputs {
        if inp != exclude {
            if found.is_some() {
                return None;
            }
            found = Some(inp);
        }
    }
    found
}

/// Fold a `BatchNormalization` into the `Conv` that produces its input.
pub(crate) fn fold_batch_norm_into_conv(
    conv: &Node,
    bn: &Node,
    weights: &mut HashMap<String, Tensor>,
) -> Option<(String, String)> {
    let w_name = conv.inputs.get(1)?;
    let w = weights.get(w_name)?;
    if w.ndim() != 4 {
        return None;
    }
    let out_c = w.shape()[0];
    if out_c == 0 {
        return None;
    }

    let scale = weights.get(bn.inputs.get(1)?)?;
    let beta = weights.get(bn.inputs.get(2)?)?;
    let mean = weights.get(bn.inputs.get(3)?)?;
    let var = weights.get(bn.inputs.get(4)?)?;
    if scale.numel() != out_c
        || beta.numel() != out_c
        || mean.numel() != out_c
        || var.numel() != out_c
    {
        return None;
    }

    let orig_bias = match conv.inputs.get(2) {
        Some(name) if !name.is_empty() => {
            let b = weights.get(name)?;
            if b.numel() != out_c {
                return None;
            }
            Some(b.as_slice().to_vec())
        }
        _ => None,
    };

    let eps = bn
        .attrs
        .get("epsilon")
        .and_then(|a| a.as_f32())
        .unwrap_or(1e-5);

    let (sc, be, mu, va) = (
        scale.as_slice(),
        beta.as_slice(),
        mean.as_slice(),
        var.as_slice(),
    );

    let mut new_w = w.clone();
    let mut new_b = vec![0.0f32; out_c];
    {
        let nw = new_w.as_mut_slice();
        let per_channel = nw.len() / out_c;
        for c in 0..out_c {
            let denom = (va[c] + eps).max(0.0).sqrt();
            if denom <= 0.0 || !denom.is_finite() {
                return None;
            }
            let a = sc[c] / denom;
            if !a.is_finite() {
                return None;
            }
            for k in 0..per_channel {
                nw[c * per_channel + k] *= a;
            }
            let b0 = orig_bias.as_ref().map(|b| b[c]).unwrap_or(0.0);
            new_b[c] = (b0 - mu[c]) * a + be[c];
        }
    }

    let w_key = format!("{}__bnfold_w", w_name);
    let b_key = format!("{}__bnfold_b", w_name);
    weights.insert(w_key.clone(), new_w);
    weights.insert(b_key.clone(), Tensor::from_vec(&[out_c], new_b).ok()?);
    Some((w_key, b_key))
}

pub(crate) fn try_fuse_hardswish(
    hs: &Node,
    mul: &Node,
    idx: usize,
    usage: &HashMap<String, usize>,
) -> Option<Node> {
    if hs.op != "HardSigmoid" || mul.op != "Mul" || hs.inputs.len() != 1 {
        return None;
    }
    let alpha = hs.attrs.get("alpha").and_then(|a| a.as_f32())?;
    let beta = hs.attrs.get("beta").and_then(|a| a.as_f32())?;
    if (alpha - 1.0 / 6.0).abs() > CONST_RTOL || (beta - 0.5).abs() > CONST_RTOL {
        return None;
    }

    let x = hs.inputs.first()?;
    let hs_out = hs.outputs.first()?;
    let y = mul.outputs.first()?;

    if !mul.inputs.contains(hs_out) || !mul.inputs.contains(x) {
        return None;
    }
    if usage.get(hs_out) != Some(&1) {
        return None;
    }

    Some(Node {
        name: format!("Fused_HardSwish_{}", idx),
        op: "HardSwish".to_string(),
        inputs: vec![x.clone()],
        outputs: vec![y.clone()],
        attrs: HashMap::new(),
    })
}

pub(crate) fn try_fuse_gelu(
    window: &[Node],
    idx: usize,
    weights: &HashMap<String, Tensor>,
    usage: &HashMap<String, usize>,
) -> Option<Node> {
    if window.len() < 5 {
        return None;
    }
    let (n0, n1, n2, n3, n4) = (&window[0], &window[1], &window[2], &window[3], &window[4]);
    if n0.op != "Div" || n1.op != "Erf" || n2.op != "Add" || n3.op != "Mul" || n4.op != "Mul" {
        return None;
    }

    let x = n0.inputs.first()?;
    let div_out = n0.outputs.first()?;
    let erf_out = n1.outputs.first()?;
    let add_out = n2.outputs.first()?;
    let mul1_out = n3.outputs.first()?;
    let gelu_out = n4.outputs.first()?;

    if n1.inputs.first() != Some(div_out)
        || !n2.inputs.contains(erf_out)
        || !n3.inputs.contains(x)
        || !n3.inputs.contains(add_out)
        || !n4.inputs.contains(mul1_out)
    {
        return None;
    }

    let div_const = n0.inputs.get(1).filter(|c| *c != x)?;
    let add_const = other_operand(&n2.inputs, erf_out)?;
    let mul_const = other_operand(&n4.inputs, mul1_out)?;
    if !is_scalar_const(weights, div_const, GELU_SQRT2)
        || !is_scalar_const(weights, add_const, 1.0)
        || !is_scalar_const(weights, mul_const, 0.5)
    {
        return None;
    }

    for t in [div_out, erf_out, add_out, mul1_out] {
        if usage.get(t) != Some(&1) {
            return None;
        }
    }

    Some(Node {
        name: format!("Fused_Gelu_{}", idx),
        op: "Gelu".to_string(),
        inputs: vec![x.clone()],
        outputs: vec![gelu_out.clone()],
        attrs: HashMap::new(),
    })
}

pub(crate) fn try_fuse_layernorm(
    window: &[Node],
    idx: usize,
    weights: &HashMap<String, Tensor>,
    usage: &HashMap<String, usize>,
) -> Option<Node> {
    if window.len() < 9 {
        return None;
    }
    let (n0, n1, n2, n3) = (&window[0], &window[1], &window[2], &window[3]);
    let (n4, n5, n6, n7, n8) = (&window[4], &window[5], &window[6], &window[7], &window[8]);
    if n0.op != "ReduceMean"
        || n1.op != "Sub"
        || n2.op != "Pow"
        || n3.op != "ReduceMean"
        || n4.op != "Add"
        || n5.op != "Sqrt"
        || n6.op != "Div"
        || n7.op != "Mul"
        || n8.op != "Add"
    {
        return None;
    }

    let x = n0.inputs.first()?;
    let mean = n0.outputs.first()?;
    let diff = n1.outputs.first()?;
    let pow = n2.outputs.first()?;
    let var = n3.outputs.first()?;
    let eps_add = n4.outputs.first()?;
    let std = n5.outputs.first()?;
    let norm = n6.outputs.first()?;
    let mul_out = n7.outputs.first()?;
    let final_out = n8.outputs.first()?;

    if !n1.inputs.contains(x)
        || !n1.inputs.contains(mean)
        || n2.inputs.first() != Some(diff)
        || n3.inputs.first() != Some(pow)
        || !n4.inputs.contains(var)
        || n5.inputs.first() != Some(eps_add)
        || n6.inputs.first() != Some(diff)
        || n6.inputs.get(1) != Some(std)
        || !n7.inputs.contains(norm)
        || !n8.inputs.contains(mul_out)
    {
        return None;
    }

    let pow_const = n2.inputs.get(1).filter(|c| *c != diff)?;
    if !is_scalar_const(weights, pow_const, 2.0) {
        return None;
    }

    if usage.get(mean) != Some(&1)
        || usage.get(diff) != Some(&2)
        || usage.get(pow) != Some(&1)
        || usage.get(var) != Some(&1)
        || usage.get(eps_add) != Some(&1)
        || usage.get(std) != Some(&1)
        || usage.get(norm) != Some(&1)
        || usage.get(mul_out) != Some(&1)
    {
        return None;
    }

    let eps_name = other_operand(&n4.inputs, var)?;
    let weight_name = other_operand(&n7.inputs, norm)?;
    let bias_name = other_operand(&n8.inputs, mul_out)?;

    let eps_val = weights
        .get(eps_name)
        .and_then(|t| t.as_slice().first().copied())?;

    let mut attrs = HashMap::new();
    attrs.insert("eps".to_string(), AttributeValue::Float(eps_val));

    Some(Node {
        name: format!("Fused_LayerNorm_{}", idx),
        op: "LayerNorm".to_string(),
        inputs: vec![x.clone(), weight_name.clone(), bias_name.clone()],
        outputs: vec![final_out.clone()],
        attrs,
    })
}

#[cfg(test)]
mod fusion_tests {
    use super::*;

    fn node(name: &str, op: &str, inputs: &[&str], outputs: &[&str]) -> Node {
        Node {
            name: name.to_string(),
            op: op.to_string(),
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            outputs: outputs.iter().map(|s| s.to_string()).collect(),
            attrs: HashMap::new(),
        }
    }

    fn consts(items: &[(&str, f32)]) -> HashMap<String, Tensor> {
        items
            .iter()
            .map(|(n, v)| {
                (
                    n.to_string(),
                    Tensor::from_vec(&[1], vec![*v]).expect("valid scalar tensor"),
                )
            })
            .collect()
    }

    fn use_once(names: &[&str]) -> HashMap<String, usize> {
        names.iter().map(|n| (n.to_string(), 1usize)).collect()
    }

    fn gelu_window() -> Vec<Node> {
        vec![
            node("d", "Div", &["x", "sqrt2"], &["d_out"]),
            node("e", "Erf", &["d_out"], &["e_out"]),
            node("a", "Add", &["e_out", "one"], &["a_out"]),
            node("m1", "Mul", &["x", "a_out"], &["m1_out"]),
            node("m2", "Mul", &["m1_out", "half"], &["y"]),
        ]
    }

    #[test]
    fn gelu_fuses_when_constants_and_usage_match() {
        let w = consts(&[("sqrt2", GELU_SQRT2), ("one", 1.0), ("half", 0.5)]);
        let u = use_once(&["d_out", "e_out", "a_out", "m1_out"]);
        let fused = try_fuse_gelu(&gelu_window(), 0, &w, &u).expect("should fuse");
        assert_eq!(fused.op, "Gelu");
        assert_eq!(fused.inputs, vec!["x".to_string()]);
        assert_eq!(fused.outputs, vec!["y".to_string()]);
    }

    #[test]
    fn gelu_rejects_wrong_constant() {
        let w = consts(&[("sqrt2", 2.0), ("one", 1.0), ("half", 0.5)]);
        let u = use_once(&["d_out", "e_out", "a_out", "m1_out"]);
        assert!(try_fuse_gelu(&gelu_window(), 0, &w, &u).is_none());
    }

    #[test]
    fn gelu_rejects_multi_use_intermediate() {
        let w = consts(&[("sqrt2", GELU_SQRT2), ("one", 1.0), ("half", 0.5)]);
        let mut u = use_once(&["d_out", "e_out", "a_out", "m1_out"]);
        u.insert("d_out".to_string(), 2);
        assert!(try_fuse_gelu(&gelu_window(), 0, &w, &u).is_none());
    }

    #[test]
    fn gelu_rejects_short_window() {
        let w = consts(&[("sqrt2", GELU_SQRT2), ("one", 1.0), ("half", 0.5)]);
        let u = HashMap::new();
        let mut win = gelu_window();
        win.pop();
        assert!(try_fuse_gelu(&win, 0, &w, &u).is_none());
    }

    fn ln_window() -> Vec<Node> {
        vec![
            node("rm", "ReduceMean", &["x"], &["mean"]),
            node("sub", "Sub", &["x", "mean"], &["diff"]),
            node("pow", "Pow", &["diff", "two"], &["pow"]),
            node("rm2", "ReduceMean", &["pow"], &["var"]),
            node("adde", "Add", &["var", "eps"], &["eps_add"]),
            node("sqrt", "Sqrt", &["eps_add"], &["std"]),
            node("div", "Div", &["diff", "std"], &["norm"]),
            node("mul", "Mul", &["norm", "w"], &["mul_out"]),
            node("addb", "Add", &["mul_out", "b"], &["y"]),
        ]
    }

    #[test]
    fn layernorm_fuses_when_constants_and_usage_match() {
        let w = consts(&[("two", 2.0), ("eps", 1e-5)]);
        let mut u = use_once(&["mean", "pow", "var", "eps_add", "std", "norm", "mul_out"]);
        u.insert("diff".to_string(), 2);
        let fused = try_fuse_layernorm(&ln_window(), 0, &w, &u).expect("should fuse");
        assert_eq!(fused.op, "LayerNorm");
        assert_eq!(fused.inputs, vec!["x", "w", "b"]);
        assert!(matches!(
            fused.attrs.get("eps"),
            Some(AttributeValue::Float(v)) if (*v - 1e-5).abs() < 1e-9
        ));
    }

    #[test]
    fn layernorm_rejects_wrong_exponent() {
        let w = consts(&[("two", 3.0), ("eps", 1e-5)]);
        let mut u = use_once(&["mean", "pow", "var", "eps_add", "std", "norm", "mul_out"]);
        u.insert("diff".to_string(), 2);
        assert!(try_fuse_layernorm(&ln_window(), 0, &w, &u).is_none());
    }

    #[test]
    fn layernorm_rejects_missing_eps_const() {
        let w = consts(&[("two", 2.0)]);
        let mut u = use_once(&["mean", "pow", "var", "eps_add", "std", "norm", "mul_out"]);
        u.insert("diff".to_string(), 2);
        assert!(try_fuse_layernorm(&ln_window(), 0, &w, &u).is_none());
    }

    #[test]
    fn layernorm_rejects_extra_diff_consumer() {
        let w = consts(&[("two", 2.0), ("eps", 1e-5)]);
        let mut u = use_once(&["mean", "pow", "var", "eps_add", "std", "norm", "mul_out"]);
        u.insert("diff".to_string(), 3);
        assert!(try_fuse_layernorm(&ln_window(), 0, &w, &u).is_none());
    }

    #[test]
    fn other_operand_is_strict() {
        let two = vec!["a".to_string(), "b".to_string()];
        assert_eq!(other_operand(&two, "a"), Some(&"b".to_string()));
        let only = vec!["a".to_string()];
        assert!(other_operand(&only, "a").is_none());
        let dup = vec!["a".to_string(), "a".to_string()];
        assert!(other_operand(&dup, "a").is_none());
        let ambiguous = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        assert!(other_operand(&ambiguous, "a").is_none());
    }
}
