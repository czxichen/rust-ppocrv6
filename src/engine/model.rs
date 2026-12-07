use crate::engine::graph::{Graph, Node};
use crate::engine::loader::load_model;
use crate::engine::optimize::optimize_graph;
use crate::error::{OcrError, Result};
use crate::ops::{self, Conv2dParams, ConvActivation, ConvTranspose2dParams, Pool2dParams};
use crate::tensor::Tensor;
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug)]
enum Operand {
    Act(usize),
    Weight(String),
}

#[derive(Clone, Debug)]
enum StaticOrOperand<T> {
    Static(T),
    Dynamic(Operand),
}

#[derive(Clone, Debug)]
struct ConvCommon {
    strides: [usize; 2],
    pads: [usize; 4],
    same_upper: bool,
    dilations: [usize; 2],
    group: usize,
    activation: ConvActivation,
}

#[derive(Clone, Debug)]
enum CompiledOp {
    Conv {
        x_or_concat: Vec<Operand>,
        is_concat: bool,
        w: Operand,
        w_name: String,
        bias: Option<Operand>,
        residual: Option<Operand>,
        cfg: ConvCommon,
        use_winograd: bool,
    },
    ConvTranspose {
        x: Operand,
        w: Operand,
        bias: Option<Operand>,
        cfg: ConvCommon,
    },
    BatchNorm {
        x: Operand,
        scale: Operand,
        bias: Operand,
        mean: Operand,
        var: Operand,
        epsilon: f32,
    },
    Relu {
        x: Operand,
    },
    Clip {
        x: Operand,
        min_val: StaticOrOperand<f32>,
        max_val: StaticOrOperand<f32>,
    },
    Sigmoid {
        x: Operand,
    },
    HardSigmoid {
        x: Operand,
        alpha: f32,
        beta: f32,
    },
    Add {
        a: Operand,
        b: Operand,
    },
    Sub {
        a: Operand,
        b: Operand,
    },
    Mul {
        a: Operand,
        b: Operand,
    },
    Div {
        a: Operand,
        b: Operand,
    },
    Pow {
        a: Operand,
        b: Operand,
    },
    Sqrt {
        x: Operand,
    },
    GlobalAveragePool {
        x: Operand,
    },
    AveragePool {
        x: Operand,
        params: Pool2dParams,
        count_include_pad: bool,
    },
    MaxPool {
        x: Operand,
        kernel_shape: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
        same_upper: bool,
    },
    MatMul {
        a: Operand,
        b: Option<Operand>,
        w_name: String,
        bias: Option<Operand>,
        transposed_b: bool,
    },
    LayerNorm {
        x: Operand,
        w: Operand,
        b: Operand,
        eps: f32,
    },
    Softmax {
        x: Operand,
        axis: isize,
    },
    ReduceMean {
        x: Operand,
        axes: StaticOrOperand<Vec<isize>>,
        keepdims: bool,
    },
    Transpose {
        x: Operand,
        perm: Vec<usize>,
    },
    Reshape {
        x: Operand,
        target_shape: StaticOrOperand<Vec<i64>>,
    },
    Shape {
        x: Operand,
    },
    Slice {
        x: Operand,
        starts: StaticOrOperand<Vec<isize>>,
        ends: StaticOrOperand<Vec<isize>>,
        axes: Option<StaticOrOperand<Vec<isize>>>,
        steps: Option<StaticOrOperand<Vec<isize>>>,
    },
    Concat {
        inputs: Vec<Operand>,
        axis: isize,
    },
    Squeeze {
        x: Operand,
        axes: Option<StaticOrOperand<Vec<usize>>>,
    },
    Resize {
        x: Operand,
        bilinear: bool,
        scales: Option<StaticOrOperand<Vec<f32>>>,
        sizes: Option<StaticOrOperand<Vec<f32>>>,
    },
    Identity {
        x: Operand,
    },
    Erf {
        x: Operand,
    },
    Gelu {
        x: Operand,
    },
    HardSwish {
        x: Operand,
    },
    Unsqueeze {
        x: Operand,
        axes: StaticOrOperand<Vec<usize>>,
    },
}

#[derive(Clone, Debug)]
struct CompiledNode {
    op: CompiledOp,
    out_slot: usize,
    /// Every activation slot read by this node (may contain duplicates if a node reads the same slot twice).
    act_reads: Vec<usize>,
}

struct CompiledPlan {
    nodes: Vec<CompiledNode>,
    num_slots: usize,
    slot_ref_counts: Vec<u16>,
    input_slots: HashMap<String, usize>,
    output_slot: usize,
}

pub struct Model {
    graph: Graph,
    weights: HashMap<String, Tensor>,
    winograd_weights: HashMap<String, Vec<Tensor>>,
    packed_conv1x1_weights: HashMap<String, ops::PackedConv1x1Weight>,
    transposed_matmul_weights: HashMap<String, Tensor>,
    quantized_matmul_weights: HashMap<String, ops::QuantizedWeight>,
    plan: CompiledPlan,
}

impl Model {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let (graph, weights) = load_model(path)?;
        Self::from_graph_and_weights(graph, weights)
    }

    /// Explicitly load an ONNX model (`.onnx`). Identical to [`Model::load`] when the
    /// path ends in `.onnx`; provided so callers can pick the loader instead of
    /// relying on extension detection. Requires the `onnx` cargo feature.
    #[cfg(feature = "onnx")]
    pub fn load_onnx<P: AsRef<Path>>(path: P) -> Result<Self> {
        let (graph, weights) = crate::engine::onnx_loader::load_onnx_model(path)?;
        Self::from_graph_and_weights(graph, weights)
    }

    /// Shared entry point: validate + optimise + compile + package a parsed `(graph, weights)`
    /// pair regardless of whether it came from a safetensors bundle or an ONNX file.
    fn from_graph_and_weights(
        mut graph: Graph,
        mut weights: HashMap<String, Tensor>,
    ) -> Result<Self> {
        if graph.inputs.is_empty() {
            return Err(OcrError::ModelError("graph declares no inputs".to_string()));
        }
        if graph.outputs.is_empty() {
            return Err(OcrError::ModelError(
                "graph declares no outputs".to_string(),
            ));
        }
        for node in &graph.nodes {
            if node.inputs.is_empty() || node.outputs.is_empty() {
                return Err(OcrError::ModelError(format!(
                    "node '{}' ({}) has {} inputs and {} outputs; both must be non-empty",
                    node.name,
                    node.op,
                    node.inputs.len(),
                    node.outputs.len()
                )));
            }
        }

        optimize_graph(&mut graph, &mut weights);

        // --- Weight Pre-packing: Winograd F(2x2, 3x3) Pretransformation ---
        let mut winograd_weights: HashMap<String, Vec<Tensor>> = HashMap::new();
        for node in &graph.nodes {
            if node.op == "Conv" && node.inputs.len() >= 2 {
                let w_name = &node.inputs[1];
                if let Some(w) = weights.get(w_name) {
                    let shape = w.shape();
                    let group = node
                        .attrs
                        .get("group")
                        .and_then(|a| a.as_i64())
                        .unwrap_or(1);
                    let strides = node
                        .attrs
                        .get("strides")
                        .and_then(|a| a.as_usize_vec())
                        .unwrap_or_else(|| vec![1, 1]);
                    let pads = node
                        .attrs
                        .get("pads")
                        .and_then(|a| a.as_usize_vec())
                        .unwrap_or_else(|| vec![0, 0, 0, 0]);
                    let dilations = node
                        .attrs
                        .get("dilations")
                        .and_then(|a| a.as_usize_vec())
                        .unwrap_or_else(|| vec![1, 1]);

                    let is_3x3_stride1 = shape.len() == 4
                        && shape[2] == 3
                        && shape[3] == 3
                        && group == 1
                        && shape[1] >= 16
                        && strides == vec![1, 1]
                        && pads == vec![1, 1, 1, 1]
                        && dilations == vec![1, 1];

                    if is_3x3_stride1 && let Ok(u) = ops::pretransform_weights_f23(w) {
                        winograd_weights.insert(w_name.clone(), u);
                    }
                }
            }
        }

        // --- Weight Pre-packing: MatMul Weight Transpose for Large Vocabulary Projection ---
        let mut transposed_matmul_weights: HashMap<String, Tensor> = HashMap::new();
        let mut releasable_weights: Vec<String> = Vec::new();
        let mut ref_counts: HashMap<&str, usize> = HashMap::new();
        for node in &graph.nodes {
            for inp in &node.inputs {
                *ref_counts.entry(inp.as_str()).or_insert(0) += 1;
            }
        }
        for out in &graph.outputs {
            *ref_counts.entry(out.as_str()).or_insert(0) += 1;
        }

        for node in &graph.nodes {
            if node.op == "MatMul" && node.inputs.len() >= 2 {
                let w_name = &node.inputs[1];
                if let Some(w) = weights.get(w_name) {
                    let shape = w.shape();
                    if shape.len() == 2
                        && shape[1] >= 1024
                        && let Ok(w_t) = w.transpose(0, 1)
                    {
                        transposed_matmul_weights.insert(w_name.clone(), w_t.to_contiguous());
                        if ref_counts.get(w_name.as_str()) == Some(&1) {
                            releasable_weights.push(w_name.clone());
                        }
                    }
                }
            }
        }

        for name in releasable_weights {
            weights.remove(&name);
        }

        // --- Weight Pre-packing: Pre-packed Panel-A Conv1x1 Weights ---
        let mut packed_conv1x1_weights: HashMap<String, ops::PackedConv1x1Weight> = HashMap::new();
        if ops::avx2_fma_enabled() || cfg!(target_arch = "aarch64") {
            for node in &graph.nodes {
                if node.op == "Conv" && node.inputs.len() >= 2 {
                    let w_name = &node.inputs[1];
                    if packed_conv1x1_weights.contains_key(w_name) {
                        continue;
                    }
                    let group = node
                        .attrs
                        .get("group")
                        .and_then(|a| a.as_i64())
                        .unwrap_or(1);
                    let strides = node
                        .attrs
                        .get("strides")
                        .and_then(|a| a.as_usize_vec())
                        .unwrap_or_else(|| vec![1, 1]);
                    let pads = node
                        .attrs
                        .get("pads")
                        .and_then(|a| a.as_usize_vec())
                        .unwrap_or_else(|| vec![0, 0, 0, 0]);
                    let dilations = node
                        .attrs
                        .get("dilations")
                        .and_then(|a| a.as_usize_vec())
                        .unwrap_or_else(|| vec![1, 1]);
                    let same_upper = node
                        .attrs
                        .get("auto_pad")
                        .and_then(|a| a.as_str())
                        .is_some_and(|s| s == "SAME_UPPER");

                    if group == 1
                        && !same_upper
                        && strides == [1, 1]
                        && pads == [0, 0, 0, 0]
                        && dilations == [1, 1]
                        && let Some(w) = weights.get(w_name)
                        && let Some(packed) = ops::PackedConv1x1Weight::from_weight(w)
                    {
                        packed_conv1x1_weights.insert(w_name.clone(), packed);
                    }
                }
            }
        }

        let quantized_matmul_weights = HashMap::new();
        let plan = compile_plan(&graph, &weights, &winograd_weights)?;

        Ok(Self {
            graph,
            weights,
            winograd_weights,
            packed_conv1x1_weights,
            transposed_matmul_weights,
            quantized_matmul_weights,
            plan,
        })
    }

    /// Quantize large projection MatMul weights to INT8 (W8A32) with SIMD acceleration.
    /// This reduces weight memory footprint by ~4x and fits into CPU L3 cache.
    pub fn quantize_matmul_weights(&mut self) {
        let names: Vec<String> = self.transposed_matmul_weights.keys().cloned().collect();
        for name in names {
            let qw =
                ops::QuantizedWeight::from_f32_transposed(&self.transposed_matmul_weights[&name]);
            self.quantized_matmul_weights.insert(name.clone(), qw);
            self.transposed_matmul_weights.remove(&name);
            self.weights.remove(&name);
        }
    }

    /// Whether any MatMul weights are quantized in this model.
    pub fn is_matmul_quantized(&self) -> bool {
        !self.quantized_matmul_weights.is_empty()
    }

    /// Total bytes held by all resident weight tensors: FP32 originals,
    /// Winograd-pretransformed kernels, transposed MatMul copies and INT8-quantized head
    /// weights.
    pub fn weight_footprint_bytes(&self) -> usize {
        let f32_bytes = |t: &Tensor| t.numel() * std::mem::size_of::<f32>();
        let original: usize = self.weights.values().map(f32_bytes).sum();
        let winograd: usize = self
            .winograd_weights
            .values()
            .flat_map(|v| v.iter())
            .map(f32_bytes)
            .sum();
        let packed_conv1x1: usize = self
            .packed_conv1x1_weights
            .values()
            .map(ops::PackedConv1x1Weight::footprint_bytes)
            .sum();
        let transposed: usize = self.transposed_matmul_weights.values().map(f32_bytes).sum();
        let quantized: usize = self
            .quantized_matmul_weights
            .values()
            .map(|q| q.data.len() + q.scales.len() * std::mem::size_of::<f32>())
            .sum();
        original + winograd + packed_conv1x1 + transposed + quantized
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    pub fn weights(&self) -> &HashMap<String, Tensor> {
        &self.weights
    }

    pub fn forward(&self, input_name: &str, input_tensor: Tensor) -> Result<Tensor> {
        let (out, _) = self.forward_internal(input_name, input_tensor, false)?;
        Ok(out)
    }

    pub fn forward_with_profile(
        &self,
        input_name: &str,
        input_tensor: Tensor,
    ) -> Result<(Tensor, HashMap<String, f64>)> {
        self.forward_internal(input_name, input_tensor, true)
    }

    fn forward_internal(
        &self,
        input_name: &str,
        input_tensor: Tensor,
        profile: bool,
    ) -> Result<(Tensor, HashMap<String, f64>)> {
        let input_slot = *self.plan.input_slots.get(input_name).ok_or_else(|| {
            OcrError::OperatorError {
                op: "Model".into(),
                msg: format!("Input tensor '{}' not found in graph inputs", input_name),
            }
        })?;

        let mut slots: Vec<Option<Tensor>> = vec![None; self.plan.num_slots];
        slots[input_slot] = Some(input_tensor);
        let mut ref_counts = self.plan.slot_ref_counts.clone();
        let mut profile_data: HashMap<String, f64> = if profile {
            HashMap::new()
        } else {
            HashMap::with_capacity(0)
        };

        for (node_idx, cnode) in self.plan.nodes.iter().enumerate() {
            let t_start = if profile {
                Some(std::time::Instant::now())
            } else {
                None
            };

            let out_tensor = match &cnode.op {
                CompiledOp::Conv {
                    x_or_concat,
                    is_concat,
                    w,
                    w_name,
                    bias,
                    residual,
                    cfg,
                    use_winograd,
                } => {
                    let res_taken = if let Some(res_op) = residual {
                        let aliases_x = matches!(
                            res_op,
                            Operand::Act(rs)
                                if x_or_concat
                                    .iter()
                                    .any(|op| matches!(op, Operand::Act(xs) if xs == rs))
                        );
                        if !aliases_x && !*is_concat && !*use_winograd {
                            take_if_last(res_op, &mut slots, &mut ref_counts)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    let w_t = self.resolve_operand(w, &slots, "Conv")?;
                    let bias_t = match bias {
                        Some(b) => Some(self.resolve_operand(b, &slots, "Conv")?),
                        None => None,
                    };
                    let x0 = self.resolve_operand(&x_or_concat[0], &slots, "Conv")?;
                    let pads = if cfg.same_upper {
                        compute_same_upper_pads(
                            x0.shape()[2],
                            x0.shape()[3],
                            w_t.shape()[2],
                            w_t.shape()[3],
                            cfg.strides[0],
                            cfg.strides[1],
                            cfg.dilations[0],
                            cfg.dilations[1],
                        )
                    } else {
                        cfg.pads
                    };
                    let params = Conv2dParams {
                        strides: cfg.strides,
                        pads,
                        dilations: cfg.dilations,
                        group: cfg.group,
                        activation: cfg.activation,
                    };

                    let spatial = x0.shape()[2] * x0.shape()[3];
                    if !*is_concat
                        && !*use_winograd
                        && cfg.group == 1
                        && cfg.strides == [1, 1]
                        && pads == [0, 0, 0, 0]
                        && cfg.dilations == [1, 1]
                        && (16..8192).contains(&spatial)
                        && let Some(packed_w) = self.packed_conv1x1_weights.get(w_name)
                        && x0.shape()[1] == packed_w.k
                    {
                        let out_shape = [x0.shape()[0], packed_w.m, x0.shape()[2], x0.shape()[3]];
                        let can_inplace = cfg.activation == ConvActivation::None
                            && res_taken
                                .as_ref()
                                .is_some_and(|t| t.is_contiguous() && t.shape() == out_shape);
                        if can_inplace {
                            let mut res_t = res_taken.unwrap();
                            ops::conv2d_1x1_packed(
                                x0,
                                packed_w,
                                bias_t,
                                ConvActivation::None,
                                ops::Accum::Add,
                                res_t.as_mut_slice(),
                            )?;
                            res_t
                        } else {
                            let mut out = Tensor::empty(&out_shape);
                            ops::conv2d_1x1_packed(
                                x0,
                                packed_w,
                                bias_t,
                                cfg.activation,
                                ops::Accum::Replace,
                                out.as_mut_slice(),
                            )?;
                            if let Some(res_t) = res_taken {
                                ops::add(&out, &res_t)?
                            } else if let Some(res_op) = residual {
                                let res_t = self.resolve_operand(res_op, &slots, "Conv")?;
                                ops::add(&out, res_t)?
                            } else {
                                out
                            }
                        }
                    } else if let Some(mut res_t) = res_taken {
                        if ops::conv2d_1x1_add_inplace(x0, w_t, bias_t, &params, &mut res_t)? {
                            res_t
                        } else {
                            let y = ops::conv2d(x0, w_t, bias_t, &params)?;
                            ops::add(&y, &res_t)?
                        }
                    } else if let Some(res_op) = residual {
                        let y = if *is_concat {
                            let mut inps = Vec::with_capacity(x_or_concat.len());
                            for op in x_or_concat {
                                inps.push(self.resolve_operand(op, &slots, "Conv")?);
                            }
                            ops::conv2d_channel_sliced(&inps, w_t, bias_t, &params)?
                        } else if *use_winograd
                            && let Some(u_weights) = self.winograd_weights.get(w_name)
                        {
                            ops::winograd_f23_conv2d(x0, u_weights, bias_t, cfg.activation)?
                        } else {
                            ops::conv2d(x0, w_t, bias_t, &params)?
                        };
                        let res_t = self.resolve_operand(res_op, &slots, "Conv")?;
                        ops::add(&y, res_t)?
                    } else if *is_concat {
                        let mut inps = Vec::with_capacity(x_or_concat.len());
                        for op in x_or_concat {
                            inps.push(self.resolve_operand(op, &slots, "Conv")?);
                        }
                        ops::conv2d_channel_sliced(&inps, w_t, bias_t, &params)?
                    } else if *use_winograd
                        && let Some(u_weights) = self.winograd_weights.get(w_name)
                    {
                        ops::winograd_f23_conv2d(x0, u_weights, bias_t, cfg.activation)?
                    } else {
                        ops::conv2d(x0, w_t, bias_t, &params)?
                    }
                }

                CompiledOp::ConvTranspose { x, w, bias, cfg } => {
                    let x_t = self.resolve_operand(x, &slots, "ConvTranspose")?;
                    let w_t = self.resolve_operand(w, &slots, "ConvTranspose")?;
                    let bias_t = match bias {
                        Some(b) => Some(self.resolve_operand(b, &slots, "ConvTranspose")?),
                        None => None,
                    };
                    let params = ConvTranspose2dParams {
                        strides: cfg.strides,
                        pads: cfg.pads,
                        dilations: cfg.dilations,
                        group: cfg.group,
                        activation: cfg.activation,
                    };
                    ops::conv_transpose2d(x_t, w_t, bias_t, &params)?
                }

                CompiledOp::BatchNorm {
                    x,
                    scale,
                    bias,
                    mean,
                    var,
                    epsilon,
                } => ops::batch_norm2d(
                    self.resolve_operand(x, &slots, "BatchNormalization")?,
                    self.resolve_operand(scale, &slots, "BatchNormalization")?,
                    self.resolve_operand(bias, &slots, "BatchNormalization")?,
                    self.resolve_operand(mean, &slots, "BatchNormalization")?,
                    self.resolve_operand(var, &slots, "BatchNormalization")?,
                    *epsilon,
                )?,

                CompiledOp::Relu { x } => {
                    if let Some(mut t) = take_if_last(x, &mut slots, &mut ref_counts) {
                        ops::relu_inplace(&mut t);
                        t
                    } else {
                        ops::relu(self.resolve_operand(x, &slots, "Relu")?)
                    }
                }

                CompiledOp::Clip {
                    x,
                    min_val,
                    max_val,
                } => {
                    let min_v = match min_val {
                        StaticOrOperand::Static(v) => *v,
                        StaticOrOperand::Dynamic(op) => {
                            self.resolve_operand(op, &slots, "Clip")?.as_slice()[0]
                        }
                    };
                    let max_v = match max_val {
                        StaticOrOperand::Static(v) => *v,
                        StaticOrOperand::Dynamic(op) => {
                            self.resolve_operand(op, &slots, "Clip")?.as_slice()[0]
                        }
                    };
                    if let Some(mut t) = take_if_last(x, &mut slots, &mut ref_counts) {
                        ops::clip_inplace(&mut t, min_v, max_v);
                        t
                    } else {
                        ops::clip(self.resolve_operand(x, &slots, "Clip")?, min_v, max_v)
                    }
                }

                CompiledOp::Sigmoid { x } => {
                    if let Some(mut t) = take_if_last(x, &mut slots, &mut ref_counts) {
                        ops::sigmoid_inplace(&mut t);
                        t
                    } else {
                        ops::sigmoid(self.resolve_operand(x, &slots, "Sigmoid")?)
                    }
                }

                CompiledOp::HardSigmoid { x, alpha, beta } => {
                    if let Some(mut t) = take_if_last(x, &mut slots, &mut ref_counts) {
                        ops::hardsigmoid_inplace(&mut t, *alpha, *beta);
                        t
                    } else {
                        ops::hardsigmoid(
                            self.resolve_operand(x, &slots, "HardSigmoid")?,
                            *alpha,
                            *beta,
                        )
                    }
                }

                CompiledOp::Add { a, b } => {
                    if let Some(mut a_t) = take_if_last(a, &mut slots, &mut ref_counts) {
                        let b_t = self.resolve_operand(b, &slots, "Add")?;
                        if ops::add_inplace(&mut a_t, b_t).is_ok() {
                            a_t
                        } else {
                            ops::add(&a_t, b_t)?
                        }
                    } else if let Some(mut b_t) = take_if_last(b, &mut slots, &mut ref_counts) {
                        let a_t = self.resolve_operand(a, &slots, "Add")?;
                        if ops::add_inplace(&mut b_t, a_t).is_ok() {
                            b_t
                        } else {
                            ops::add(a_t, &b_t)?
                        }
                    } else {
                        ops::add(
                            self.resolve_operand(a, &slots, "Add")?,
                            self.resolve_operand(b, &slots, "Add")?,
                        )?
                    }
                }

                CompiledOp::Sub { a, b } => {
                    if let Some(mut a_t) = take_if_last(a, &mut slots, &mut ref_counts) {
                        let b_t = self.resolve_operand(b, &slots, "Sub")?;
                        if a_t.shape() == b_t.shape() && a_t.is_contiguous() && b_t.is_contiguous()
                        {
                            ops::sub_inplace(&mut a_t, b_t)?;
                            a_t
                        } else {
                            ops::sub(&a_t, b_t)?
                        }
                    } else {
                        ops::sub(
                            self.resolve_operand(a, &slots, "Sub")?,
                            self.resolve_operand(b, &slots, "Sub")?,
                        )?
                    }
                }

                CompiledOp::Mul { a, b } => {
                    if let Some(mut a_t) = take_if_last(a, &mut slots, &mut ref_counts) {
                        let b_t = self.resolve_operand(b, &slots, "Mul")?;
                        if ops::mul_inplace(&mut a_t, b_t).is_ok() {
                            a_t
                        } else {
                            ops::mul(&a_t, b_t)?
                        }
                    } else if let Some(mut b_t) = take_if_last(b, &mut slots, &mut ref_counts) {
                        let a_t = self.resolve_operand(a, &slots, "Mul")?;
                        if ops::mul_inplace(&mut b_t, a_t).is_ok() {
                            b_t
                        } else {
                            ops::mul(a_t, &b_t)?
                        }
                    } else {
                        ops::mul(
                            self.resolve_operand(a, &slots, "Mul")?,
                            self.resolve_operand(b, &slots, "Mul")?,
                        )?
                    }
                }

                CompiledOp::Div { a, b } => {
                    if let Some(mut a_t) = take_if_last(a, &mut slots, &mut ref_counts) {
                        let b_t = self.resolve_operand(b, &slots, "Div")?;
                        if a_t.shape() == b_t.shape() && a_t.is_contiguous() && b_t.is_contiguous()
                        {
                            ops::div_inplace(&mut a_t, b_t)?;
                            a_t
                        } else {
                            ops::div(&a_t, b_t)?
                        }
                    } else {
                        ops::div(
                            self.resolve_operand(a, &slots, "Div")?,
                            self.resolve_operand(b, &slots, "Div")?,
                        )?
                    }
                }

                CompiledOp::Pow { a, b } => ops::pow(
                    self.resolve_operand(a, &slots, "Pow")?,
                    self.resolve_operand(b, &slots, "Pow")?,
                )?,

                CompiledOp::Sqrt { x } => {
                    if let Some(mut t) = take_if_last(x, &mut slots, &mut ref_counts) {
                        ops::sqrt_inplace(&mut t);
                        t
                    } else {
                        ops::sqrt(self.resolve_operand(x, &slots, "Sqrt")?)
                    }
                }

                CompiledOp::GlobalAveragePool { x } => {
                    ops::global_avg_pool2d(self.resolve_operand(x, &slots, "GlobalAveragePool")?)?
                }

                CompiledOp::AveragePool {
                    x,
                    params,
                    count_include_pad,
                } => ops::avg_pool2d(
                    self.resolve_operand(x, &slots, "AveragePool")?,
                    params,
                    *count_include_pad,
                )?,

                CompiledOp::MaxPool {
                    x,
                    kernel_shape,
                    strides,
                    pads,
                    same_upper,
                } => {
                    let x_t = self.resolve_operand(x, &slots, "MaxPool")?;
                    let resolved_pads = if *same_upper {
                        compute_same_upper_pads(
                            x_t.shape()[2],
                            x_t.shape()[3],
                            kernel_shape[0],
                            kernel_shape[1],
                            strides[0],
                            strides[1],
                            1,
                            1,
                        )
                    } else {
                        *pads
                    };
                    let params = Pool2dParams {
                        kernel_shape: *kernel_shape,
                        strides: *strides,
                        pads: resolved_pads,
                    };
                    ops::max_pool2d(x_t, &params)?
                }

                CompiledOp::MatMul {
                    a,
                    b,
                    w_name,
                    bias,
                    transposed_b,
                } => {
                    let a_t = self.resolve_operand(a, &slots, "MatMul")?;
                    let bias_t = match bias {
                        Some(bs) => Some(self.resolve_operand(bs, &slots, "MatMul")?),
                        None => None,
                    };

                    if let Some(qw) = self.quantized_matmul_weights.get(w_name) {
                        ops::matmul_quantized_b(a_t, qw, bias_t)?
                    } else if let Some(w_t) = self.transposed_matmul_weights.get(w_name) {
                        ops::matmul_transposed_b(a_t, w_t, bias_t)?
                    } else {
                        let b_t = match b {
                            Some(op) => self.resolve_operand(op, &slots, "MatMul")?,
                            None => self.weights.get(w_name).ok_or_else(|| {
                                OcrError::OperatorError {
                                    op: "MatMul".into(),
                                    msg: format!("Input tensor '{}' not found", w_name),
                                }
                            })?,
                        };
                        if *transposed_b {
                            ops::matmul_with_transposed_b(a_t, b_t, bias_t)?
                        } else {
                            ops::matmul_with_bias(a_t, b_t, bias_t)?
                        }
                    }
                }

                CompiledOp::LayerNorm { x, w, b, eps } => {
                    let x_t = self.resolve_operand(x, &slots, "LayerNorm")?;
                    let w_t = self.resolve_operand(w, &slots, "LayerNorm")?;
                    let b_t = self.resolve_operand(b, &slots, "LayerNorm")?;
                    ops::layer_norm(x_t, w_t.shape(), Some(w_t), Some(b_t), *eps)?
                }

                CompiledOp::Softmax { x, axis } => {
                    if let Some(mut t) = take_if_last(x, &mut slots, &mut ref_counts) {
                        ops::softmax_inplace(&mut t, *axis)?;
                        t
                    } else {
                        ops::softmax(self.resolve_operand(x, &slots, "Softmax")?, *axis)?
                    }
                }

                CompiledOp::ReduceMean { x, axes, keepdims } => {
                    let x_t = self.resolve_operand(x, &slots, "ReduceMean")?;
                    match axes {
                        StaticOrOperand::Static(ax) => ops::reduce_mean(x_t, ax, *keepdims)?,
                        StaticOrOperand::Dynamic(op) => {
                            let ax: Vec<isize> = self
                                .resolve_operand(op, &slots, "ReduceMean")?
                                .to_i64_vec()
                                .into_iter()
                                .map(|v| v as isize)
                                .collect();
                            ops::reduce_mean(x_t, &ax, *keepdims)?
                        }
                    }
                }

                CompiledOp::Transpose { x, perm } => {
                    if let Some(t) = take_if_last(x, &mut slots, &mut ref_counts) {
                        t.into_permute(perm)?
                    } else {
                        self.resolve_operand(x, &slots, "Transpose")?.permute(perm)?
                    }
                }

                CompiledOp::Reshape { x, target_shape } => {
                    let owned_target;
                    let target: &[i64] = match target_shape {
                        StaticOrOperand::Static(v) => v.as_slice(),
                        StaticOrOperand::Dynamic(op) => {
                            owned_target = self
                                .resolve_operand(op, &slots, "Reshape")?
                                .to_i64_vec();
                            &owned_target
                        }
                    };
                    let (in_ndim, in_numel, in_shape) = {
                        let xt = self.resolve_operand(x, &slots, "Reshape")?;
                        (xt.ndim(), xt.numel(), xt.shape().to_vec())
                    };
                    let resolved_shape = resolve_reshape_dims(in_ndim, in_numel, &in_shape, target)?;
                    if let Some(t) = take_if_last(x, &mut slots, &mut ref_counts) {
                        t.into_reshape(&resolved_shape)?
                    } else {
                        self.resolve_operand(x, &slots, "Reshape")?
                            .reshape(&resolved_shape)?
                    }
                }

                CompiledOp::Shape { x } => {
                    let xt = self.resolve_operand(x, &slots, "Shape")?;
                    let shape_vec: Vec<i64> = xt.shape().iter().map(|&s| s as i64).collect();
                    Tensor::from_i64_slice(&[shape_vec.len()], &shape_vec)?
                }

                CompiledOp::Slice {
                    x,
                    starts,
                    ends,
                    axes,
                    steps,
                } => {
                    let xt = self.resolve_operand(x, &slots, "Slice")?;
                    let dyn_starts;
                    let starts_s = match starts {
                        StaticOrOperand::Static(v) => v.as_slice(),
                        StaticOrOperand::Dynamic(op) => {
                            dyn_starts = self
                                .resolve_operand(op, &slots, "Slice")?
                                .to_i64_vec()
                                .into_iter()
                                .map(|v| v as isize)
                                .collect::<Vec<_>>();
                            &dyn_starts
                        }
                    };
                    let dyn_ends;
                    let ends_s = match ends {
                        StaticOrOperand::Static(v) => v.as_slice(),
                        StaticOrOperand::Dynamic(op) => {
                            dyn_ends = self
                                .resolve_operand(op, &slots, "Slice")?
                                .to_i64_vec()
                                .into_iter()
                                .map(|v| v as isize)
                                .collect::<Vec<_>>();
                            &dyn_ends
                        }
                    };
                    let dyn_axes;
                    let axes_s = match axes {
                        None => None,
                        Some(StaticOrOperand::Static(v)) => Some(v.as_slice()),
                        Some(StaticOrOperand::Dynamic(op)) => {
                            dyn_axes = self
                                .resolve_operand(op, &slots, "Slice")?
                                .to_i64_vec()
                                .into_iter()
                                .map(|v| v as isize)
                                .collect::<Vec<_>>();
                            Some(dyn_axes.as_slice())
                        }
                    };
                    let dyn_steps;
                    let steps_s = match steps {
                        None => None,
                        Some(StaticOrOperand::Static(v)) => Some(v.as_slice()),
                        Some(StaticOrOperand::Dynamic(op)) => {
                            dyn_steps = self
                                .resolve_operand(op, &slots, "Slice")?
                                .to_i64_vec()
                                .into_iter()
                                .map(|v| v as isize)
                                .collect::<Vec<_>>();
                            Some(dyn_steps.as_slice())
                        }
                    };
                    ops::slice_op(xt, starts_s, ends_s, axes_s, steps_s)?
                }

                CompiledOp::Concat { inputs, axis } => {
                    let mut input_tensors = Vec::with_capacity(inputs.len());
                    for inp in inputs {
                        input_tensors.push(self.resolve_operand(inp, &slots, "Concat")?);
                    }
                    ops::concat(&input_tensors, *axis)?
                }

                CompiledOp::Squeeze { x, axes } => {
                    let xt = self.resolve_operand(x, &slots, "Squeeze")?;
                    let dyn_axes;
                    let axes_s = match axes {
                        None => None,
                        Some(StaticOrOperand::Static(v)) => Some(v.as_slice()),
                        Some(StaticOrOperand::Dynamic(op)) => {
                            dyn_axes = self
                                .resolve_operand(op, &slots, "Squeeze")?
                                .as_slice()
                                .iter()
                                .map(|&v| v as usize)
                                .collect::<Vec<_>>();
                            Some(dyn_axes.as_slice())
                        }
                    };
                    xt.squeeze(axes_s)?
                }

                CompiledOp::Resize {
                    x,
                    bilinear,
                    scales,
                    sizes,
                } => {
                    let xt = self.resolve_operand(x, &slots, "Resize")?;
                    let in_h = *xt.shape().get(2).ok_or_else(|| OcrError::OperatorError {
                        op: "Resize".into(),
                        msg: format!("expected a 4D NCHW input, got shape {:?}", xt.shape()),
                    })?;
                    let in_w = *xt.shape().get(3).ok_or_else(|| OcrError::OperatorError {
                        op: "Resize".into(),
                        msg: format!("expected a 4D NCHW input, got shape {:?}", xt.shape()),
                    })?;

                    let (target_h, target_w) = if let Some(sc) = scales {
                        let dyn_sc;
                        let s = match sc {
                            StaticOrOperand::Static(v) => v.as_slice(),
                            StaticOrOperand::Dynamic(op) => {
                                dyn_sc = self.resolve_operand(op, &slots, "Resize")?.as_slice().to_vec();
                                &dyn_sc
                            }
                        };
                        if s.len() >= 4 {
                            (
                                (in_h as f32 * s[2]).floor().max(1.0) as usize,
                                (in_w as f32 * s[3]).floor().max(1.0) as usize,
                            )
                        } else {
                            (in_h * 2, in_w * 2)
                        }
                    } else if let Some(sz) = sizes {
                        let dyn_sz;
                        let s = match sz {
                            StaticOrOperand::Static(v) => v.as_slice(),
                            StaticOrOperand::Dynamic(op) => {
                                dyn_sz = self.resolve_operand(op, &slots, "Resize")?.as_slice().to_vec();
                                &dyn_sz
                            }
                        };
                        let th = s.get(2).copied().unwrap_or(0.0);
                        let tw = s.get(3).copied().unwrap_or(0.0);
                        if th < 1.0 || tw < 1.0 {
                            return Err(OcrError::OperatorError {
                                op: "Resize".into(),
                                msg: format!(
                                    "`sizes` must provide positive H/W, got [{}, {}]",
                                    th, tw
                                ),
                            });
                        }
                        (th as usize, tw as usize)
                    } else {
                        (in_h * 2, in_w * 2)
                    };

                    if *bilinear {
                        ops::resize_bilinear_2d(xt, target_h, target_w, false)?
                    } else {
                        ops::resize_nearest_2d(xt, target_h, target_w)?
                    }
                }

                CompiledOp::Identity { x } => {
                    if let Some(t) = take_if_last(x, &mut slots, &mut ref_counts) {
                        t
                    } else {
                        self.resolve_operand(x, &slots, "Identity")?.clone()
                    }
                }

                CompiledOp::Erf { x } => {
                    if let Some(mut t) = take_if_last(x, &mut slots, &mut ref_counts) {
                        ops::erf_inplace(&mut t);
                        t
                    } else {
                        ops::erf(self.resolve_operand(x, &slots, "Erf")?)
                    }
                }

                CompiledOp::Gelu { x } => {
                    if let Some(mut t) = take_if_last(x, &mut slots, &mut ref_counts) {
                        ops::gelu_inplace(&mut t);
                        t
                    } else {
                        ops::gelu(self.resolve_operand(x, &slots, "Gelu")?)
                    }
                }

                CompiledOp::HardSwish { x } => {
                    if let Some(mut t) = take_if_last(x, &mut slots, &mut ref_counts) {
                        ops::hardswish_inplace(&mut t);
                        t
                    } else {
                        ops::hardswish(self.resolve_operand(x, &slots, "HardSwish")?)
                    }
                }

                CompiledOp::Unsqueeze { x, axes } => {
                    let xt = self.resolve_operand(x, &slots, "Unsqueeze")?;
                    let dyn_axes;
                    let ax = match axes {
                        StaticOrOperand::Static(v) => v.as_slice(),
                        StaticOrOperand::Dynamic(op) => {
                            dyn_axes = self
                                .resolve_operand(op, &slots, "Unsqueeze")?
                                .as_slice()
                                .iter()
                                .map(|&v| v as usize)
                                .collect::<Vec<_>>();
                            &dyn_axes
                        }
                    };
                    if xt.numel() == 1 && ax == [0] && xt.ndim() == 1 && xt.shape() == [1] {
                        xt.clone()
                    } else {
                        let mut cur = xt.clone();
                        for &axis in ax {
                            cur = cur.unsqueeze(axis)?;
                        }
                        cur
                    }
                }
            };

            if let Some(t0) = t_start {
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let op_key = self.format_profile_key(&self.graph.nodes[node_idx], &out_tensor);
                *profile_data.entry(op_key).or_insert(0.0) += ms;
            }

            slots[cnode.out_slot] = Some(out_tensor);

            // Eager garbage collection for intermediate activations
            for &in_slot in &cnode.act_reads {
                if ref_counts[in_slot] > 0 {
                    ref_counts[in_slot] -= 1;
                    if ref_counts[in_slot] == 0 {
                        slots[in_slot] = None;
                    }
                }
            }
        }

        let final_tensor = slots[self.plan.output_slot].take().ok_or_else(|| {
            OcrError::ModelError(format!(
                "Output tensor '{}' not found after graph execution",
                self.graph.outputs[0]
            ))
        })?;

        Ok((final_tensor, profile_data))
    }

    #[inline]
    fn resolve_operand<'a>(
        &'a self,
        op: &Operand,
        slots: &'a [Option<Tensor>],
        op_name: &str,
    ) -> Result<&'a Tensor> {
        match op {
            Operand::Act(slot) => slots[*slot].as_ref().ok_or_else(|| OcrError::OperatorError {
                op: op_name.into(),
                msg: format!("Activation slot {} not populated", slot),
            }),
            Operand::Weight(name) => {
                self.weights
                    .get(name)
                    .ok_or_else(|| OcrError::OperatorError {
                        op: op_name.into(),
                        msg: format!("Weight tensor '{}' not found", name),
                    })
            }
        }
    }

    fn format_profile_key(&self, node: &Node, out_tensor: &Tensor) -> String {

        if node.op == "Conv" {
            let w_name = &node.inputs[1];
            let w = self.weights.get(w_name);
            let shape = w.map(|t| t.shape()).unwrap_or(&[]);
            let group = node.attrs.get("group").and_then(|a| a.as_i64()).unwrap_or(1);
            if shape.len() >= 4 && shape[2] == 1 && shape[3] == 1 && group == 1 {
                let act = node
                    .attrs
                    .get("activation")
                    .and_then(|a| a.as_str())
                    .unwrap_or("None");
                format!(
                    "Conv1x1: {} ({}x{}) act={} out={:?}",
                    node.name,
                    shape[0],
                    shape[1],
                    act,
                    out_tensor.shape()
                )
            } else if shape.len() >= 4 && group > 1 && shape[1] == 1 {
                let strides = node
                    .attrs
                    .get("strides")
                    .and_then(|a| a.as_usize_vec())
                    .unwrap_or_default();
                format!(
                    "ConvDW: {} {:?} s={:?} out={:?}",
                    node.name,
                    shape,
                    strides,
                    out_tensor.shape()
                )
            } else {
                let is_wino = self.winograd_weights.contains_key(w_name);
                let strides = node
                    .attrs
                    .get("strides")
                    .and_then(|a| a.as_usize_vec())
                    .unwrap_or_default();
                let pads = node
                    .attrs
                    .get("pads")
                    .and_then(|a| a.as_usize_vec())
                    .unwrap_or_default();
                format!(
                    "Conv: {} {:?} s={:?} p={:?} out={:?} wino={}",
                    node.name,
                    shape,
                    strides,
                    pads,
                    out_tensor.shape(),
                    is_wino
                )
            }
        } else if node.op == "MaxPool" {
            let k = node
                .attrs
                .get("kernel_shape")
                .and_then(|a| a.as_usize_vec())
                .unwrap_or_default();
            let s = node
                .attrs
                .get("strides")
                .and_then(|a| a.as_usize_vec())
                .unwrap_or_default();
            let p = node
                .attrs
                .get("pads")
                .and_then(|a| a.as_usize_vec())
                .unwrap_or_default();
            format!("MaxPool: {} k={:?} s={:?} p={:?}", node.name, k, s, p)
        } else if node.op == "MatMul" {
            let s1 = self
                .weights
                .get(node.inputs[1].as_str())
                .or_else(|| self.transposed_matmul_weights.get(node.inputs[1].as_str()))
                .map(|t| t.shape().to_vec())
                .unwrap_or_default();
            let is_q = self.quantized_matmul_weights.contains_key(&node.inputs[1]);
            let is_t = self.transposed_matmul_weights.contains_key(&node.inputs[1]);
            format!(
                "MatMul: {} out={:?} x {:?} (quantized={}, transposed={})",
                node.name,
                out_tensor.shape(),
                s1,
                is_q,
                is_t
            )
        } else if node.op == "Transpose" {
            let perm = node
                .attrs
                .get("perm")
                .and_then(|a| a.as_usize_vec())
                .unwrap_or_default();
            format!(
                "Transpose: {} out={:?} perm={:?}",
                node.name,
                out_tensor.shape(),
                perm
            )
        } else if node.op == "Concat" {
            let axis = node.attrs.get("axis").and_then(|a| a.as_i64()).unwrap_or(0);
            format!(
                "Concat: {} axis={} in={:?} out={:?}",
                node.name,
                axis,
                node.inputs,
                out_tensor.shape()
            )
        } else {
            format!("{}: {}", node.op, node.name)
        }
    }
}

#[inline]
fn take_if_last(
    op: &Operand,
    slots: &mut [Option<Tensor>],
    ref_counts: &mut [u16],
) -> Option<Tensor> {
    if let Operand::Act(slot) = *op
        && ref_counts[slot] == 1
        && slots[slot].is_some()
    {
        ref_counts[slot] = 0;
        return slots[slot].take();
    }
    None
}

fn compile_plan(
    graph: &Graph,
    weights: &HashMap<String, Tensor>,
    winograd_weights: &HashMap<String, Vec<Tensor>>,
) -> Result<CompiledPlan> {
    let mut name_to_slot: HashMap<String, usize> = HashMap::new();
    let mut num_slots = 0usize;

    let mut get_or_alloc_slot = |name: &str| -> usize {
        if let Some(&s) = name_to_slot.get(name) {
            s
        } else {
            let s = num_slots;
            num_slots += 1;
            name_to_slot.insert(name.to_string(), s);
            s
        }
    };

    let mut input_slots = HashMap::new();
    for inp in &graph.inputs {
        let s = get_or_alloc_slot(inp);
        input_slots.insert(inp.clone(), s);
    }

    for node in &graph.nodes {
        get_or_alloc_slot(&node.outputs[0]);
    }

    let output_slot = get_or_alloc_slot(&graph.outputs[0]);

    let resolve_op = |name: &str,
                      weights: &HashMap<String, Tensor>,
                      name_to_slot: &HashMap<String, usize>,
                      act_reads: &mut Vec<usize>,
                      node: &Node|
     -> Result<Operand> {
        if let Some(&slot) = name_to_slot.get(name) {
            act_reads.push(slot);
            Ok(Operand::Act(slot))
        } else if weights.contains_key(name) {
            Ok(Operand::Weight(name.to_string()))
        } else {
            Err(OcrError::OperatorError {
                op: node.op.clone(),
                msg: format!("Input tensor '{}' not found for node '{}'", name, node.name),
            })
        }
    };

    let mut compiled_nodes = Vec::with_capacity(graph.nodes.len());
    let mut slot_ref_counts = vec![0u16; num_slots];

    for node in &graph.nodes {
        let out_slot = name_to_slot[&node.outputs[0]];
        let mut act_reads = Vec::with_capacity(node.inputs.len());

        let compiled_op = match node.op.as_str() {
            "Conv" => {
                let concat_inps_opt = node.attrs.get("concat_inputs").and_then(|a| a.as_strings());
                let (x_or_concat, is_concat) = if let Some(concat_inps) = concat_inps_opt {
                    let mut ops = Vec::with_capacity(concat_inps.len());
                    for name in concat_inps {
                        ops.push(resolve_op(name, weights, &name_to_slot, &mut act_reads, node)?);
                    }
                    (ops, true)
                } else {
                    (
                        vec![resolve_op(
                            &node.inputs[0],
                            weights,
                            &name_to_slot,
                            &mut act_reads,
                            node,
                        )?],
                        false,
                    )
                };
                let w_name = node.inputs[1].clone();
                let w = resolve_op(&w_name, weights, &name_to_slot, &mut act_reads, node)?;
                let bias = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    Some(resolve_op(
                        &node.inputs[2],
                        weights,
                        &name_to_slot,
                        &mut act_reads,
                        node,
                    )?)
                } else {
                    None
                };
                let residual = match node.attrs.get("residual_input").and_then(|a| a.as_str()) {
                    Some(res_name) => Some(resolve_op(
                        res_name,
                        weights,
                        &name_to_slot,
                        &mut act_reads,
                        node,
                    )?),
                    None => None,
                };
                let cfg = parse_conv_common(node)?;
                let use_winograd = !is_concat && winograd_weights.contains_key(&w_name);
                CompiledOp::Conv {
                    x_or_concat,
                    is_concat,
                    w,
                    w_name,
                    bias,
                    residual,
                    cfg,
                    use_winograd,
                }
            }

            "ConvTranspose" => {
                let x = resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?;
                let w = resolve_op(&node.inputs[1], weights, &name_to_slot, &mut act_reads, node)?;
                let bias = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    Some(resolve_op(
                        &node.inputs[2],
                        weights,
                        &name_to_slot,
                        &mut act_reads,
                        node,
                    )?)
                } else {
                    None
                };
                let cfg = parse_conv_common(node)?;
                CompiledOp::ConvTranspose { x, w, bias, cfg }
            }

            "BatchNormalization" => CompiledOp::BatchNorm {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
                scale: resolve_op(&node.inputs[1], weights, &name_to_slot, &mut act_reads, node)?,
                bias: resolve_op(&node.inputs[2], weights, &name_to_slot, &mut act_reads, node)?,
                mean: resolve_op(&node.inputs[3], weights, &name_to_slot, &mut act_reads, node)?,
                var: resolve_op(&node.inputs[4], weights, &name_to_slot, &mut act_reads, node)?,
                epsilon: node
                    .attrs
                    .get("epsilon")
                    .and_then(|a| a.as_f32())
                    .unwrap_or(1e-5),
            },

            "Relu" => CompiledOp::Relu {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "Clip" => {
                let x = resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?;
                let min_val = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    let name = &node.inputs[1];
                    if let Some(t) = weights.get(name) {
                        StaticOrOperand::Static(t.as_slice()[0])
                    } else {
                        StaticOrOperand::Dynamic(resolve_op(
                            name,
                            weights,
                            &name_to_slot,
                            &mut act_reads,
                            node,
                        )?)
                    }
                } else {
                    StaticOrOperand::Static(
                        node.attrs
                            .get("min")
                            .and_then(|a| a.as_f32())
                            .unwrap_or(f32::NEG_INFINITY),
                    )
                };
                let max_val = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    let name = &node.inputs[2];
                    if let Some(t) = weights.get(name) {
                        StaticOrOperand::Static(t.as_slice()[0])
                    } else {
                        StaticOrOperand::Dynamic(resolve_op(
                            name,
                            weights,
                            &name_to_slot,
                            &mut act_reads,
                            node,
                        )?)
                    }
                } else {
                    StaticOrOperand::Static(
                        node.attrs
                            .get("max")
                            .and_then(|a| a.as_f32())
                            .unwrap_or(f32::INFINITY),
                    )
                };
                CompiledOp::Clip {
                    x,
                    min_val,
                    max_val,
                }
            }

            "Sigmoid" => CompiledOp::Sigmoid {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "HardSigmoid" => CompiledOp::HardSigmoid {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
                alpha: node
                    .attrs
                    .get("alpha")
                    .and_then(|a| a.as_f32())
                    .unwrap_or(0.2),
                beta: node
                    .attrs
                    .get("beta")
                    .and_then(|a| a.as_f32())
                    .unwrap_or(0.5),
            },

            "Add" => CompiledOp::Add {
                a: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
                b: resolve_op(&node.inputs[1], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "Sub" => CompiledOp::Sub {
                a: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
                b: resolve_op(&node.inputs[1], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "Mul" => CompiledOp::Mul {
                a: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
                b: resolve_op(&node.inputs[1], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "Div" => CompiledOp::Div {
                a: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
                b: resolve_op(&node.inputs[1], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "Pow" => CompiledOp::Pow {
                a: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
                b: resolve_op(&node.inputs[1], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "Sqrt" => CompiledOp::Sqrt {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "GlobalAveragePool" => CompiledOp::GlobalAveragePool {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "AveragePool" => {
                let x = resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?;
                let k = pair_attr(node, "kernel_shape", [2, 2]);
                let s = pair_attr(node, "strides", [1, 1]);
                let p = quad_attr(node, "pads", [0, 0, 0, 0]);
                let count_include_pad = node
                    .attrs
                    .get("count_include_pad")
                    .and_then(|a| a.as_i64())
                    .unwrap_or(0)
                    != 0;
                CompiledOp::AveragePool {
                    x,
                    params: Pool2dParams {
                        kernel_shape: k,
                        strides: s,
                        pads: p,
                    },
                    count_include_pad,
                }
            }

            "MaxPool" => {
                let x = resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?;
                let kernel_shape = pair_attr(node, "kernel_shape", [2, 2]);
                let strides = pair_attr(node, "strides", [1, 1]);
                let same_upper = node
                    .attrs
                    .get("auto_pad")
                    .and_then(|a| a.as_str())
                    .is_some_and(|s| s == "SAME_UPPER");
                let pads = quad_attr(node, "pads", [0, 0, 0, 0]);
                CompiledOp::MaxPool {
                    x,
                    kernel_shape,
                    strides,
                    pads,
                    same_upper,
                }
            }

            "MatMul" => {
                let a = resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?;
                let w_name = node.inputs[1].clone();
                let b = if let Some(&slot) = name_to_slot.get(w_name.as_str()) {
                    act_reads.push(slot);
                    Some(Operand::Act(slot))
                } else if weights.contains_key(&w_name)
                    || node.attrs.get("transposed_b").and_then(|a| a.as_i64()).unwrap_or(0) == 0
                {
                    // Static weight (possibly moved into transposed_matmul_weights)
                    None
                } else {
                    None
                };
                let bias = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    Some(resolve_op(
                        &node.inputs[2],
                        weights,
                        &name_to_slot,
                        &mut act_reads,
                        node,
                    )?)
                } else {
                    None
                };
                let transposed_b = node
                    .attrs
                    .get("transposed_b")
                    .and_then(|a| a.as_i64())
                    .unwrap_or(0)
                    != 0;
                CompiledOp::MatMul {
                    a,
                    b,
                    w_name,
                    bias,
                    transposed_b,
                }
            }

            "LayerNorm" => CompiledOp::LayerNorm {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
                w: resolve_op(&node.inputs[1], weights, &name_to_slot, &mut act_reads, node)?,
                b: resolve_op(&node.inputs[2], weights, &name_to_slot, &mut act_reads, node)?,
                eps: node
                    .attrs
                    .get("eps")
                    .and_then(|a| a.as_f32())
                    .unwrap_or(1e-5),
            },

            "Softmax" => CompiledOp::Softmax {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
                axis: node.attrs.get("axis").and_then(|a| a.as_i64()).unwrap_or(-1) as isize,
            },

            "ReduceMean" => {
                let x = resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?;
                let axes = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    let name = &node.inputs[1];
                    if let Some(t) = weights.get(name) {
                        StaticOrOperand::Static(
                            t.to_i64_vec().into_iter().map(|v| v as isize).collect(),
                        )
                    } else {
                        StaticOrOperand::Dynamic(resolve_op(
                            name,
                            weights,
                            &name_to_slot,
                            &mut act_reads,
                            node,
                        )?)
                    }
                } else if let Some(a) = node.attrs.get("axes").and_then(|a| a.as_i64_vec()) {
                    StaticOrOperand::Static(a.into_iter().map(|v| v as isize).collect())
                } else {
                    StaticOrOperand::Static(vec![-1])
                };
                let keepdims = node
                    .attrs
                    .get("keepdims")
                    .and_then(|a| a.as_i64())
                    .unwrap_or(1)
                    != 0;
                CompiledOp::ReduceMean { x, axes, keepdims }
            }

            "Transpose" => {
                let x = resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?;
                let perm = node
                    .attrs
                    .get("perm")
                    .and_then(|a| a.as_usize_vec())
                    .ok_or_else(|| OcrError::OperatorError {
                        op: "Transpose".into(),
                        msg: "Missing 'perm' attribute".into(),
                    })?;
                CompiledOp::Transpose { x, perm }
            }

            "Reshape" => {
                let x = resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?;
                let shape_name = &node.inputs[1];
                let target_shape = if let Some(t) = weights.get(shape_name) {
                    StaticOrOperand::Static(t.to_i64_vec())
                } else {
                    StaticOrOperand::Dynamic(resolve_op(
                        shape_name,
                        weights,
                        &name_to_slot,
                        &mut act_reads,
                        node,
                    )?)
                };
                CompiledOp::Reshape { x, target_shape }
            }

            "Shape" => CompiledOp::Shape {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "Slice" => {
                let x = resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?;
                let resolve_isize_vec = |name: &str,
                                         act_reads: &mut Vec<usize>|
                 -> Result<StaticOrOperand<Vec<isize>>> {
                    if let Some(t) = weights.get(name) {
                        Ok(StaticOrOperand::Static(
                            t.to_i64_vec().into_iter().map(|v| v as isize).collect(),
                        ))
                    } else {
                        Ok(StaticOrOperand::Dynamic(resolve_op(
                            name,
                            weights,
                            &name_to_slot,
                            act_reads,
                            node,
                        )?))
                    }
                };
                let (starts, ends, axes, steps) = if node.inputs.len() >= 3 {
                    let starts = resolve_isize_vec(&node.inputs[1], &mut act_reads)?;
                    let ends = resolve_isize_vec(&node.inputs[2], &mut act_reads)?;
                    let axes = if node.inputs.len() > 3 && !node.inputs[3].is_empty() {
                        Some(resolve_isize_vec(&node.inputs[3], &mut act_reads)?)
                    } else {
                        None
                    };
                    let steps = if node.inputs.len() > 4 && !node.inputs[4].is_empty() {
                        Some(resolve_isize_vec(&node.inputs[4], &mut act_reads)?)
                    } else {
                        None
                    };
                    (starts, ends, axes, steps)
                } else {
                    let s = node
                        .attrs
                        .get("starts")
                        .and_then(|a| a.as_i64_vec())
                        .unwrap_or_default()
                        .into_iter()
                        .map(|v| v as isize)
                        .collect();
                    let e = node
                        .attrs
                        .get("ends")
                        .and_then(|a| a.as_i64_vec())
                        .unwrap_or_default()
                        .into_iter()
                        .map(|v| v as isize)
                        .collect();
                    let ax = node
                        .attrs
                        .get("axes")
                        .and_then(|a| a.as_i64_vec())
                        .map(|v| v.into_iter().map(|x| x as isize).collect());
                    let st = node
                        .attrs
                        .get("steps")
                        .and_then(|a| a.as_i64_vec())
                        .map(|v| v.into_iter().map(|x| x as isize).collect());
                    (
                        StaticOrOperand::Static(s),
                        StaticOrOperand::Static(e),
                        ax.map(StaticOrOperand::Static),
                        st.map(StaticOrOperand::Static),
                    )
                };
                CompiledOp::Slice {
                    x,
                    starts,
                    ends,
                    axes,
                    steps,
                }
            }

            "Concat" => {
                let mut inputs = Vec::with_capacity(node.inputs.len());
                for inp in &node.inputs {
                    inputs.push(resolve_op(inp, weights, &name_to_slot, &mut act_reads, node)?);
                }
                let axis = node.attrs.get("axis").and_then(|a| a.as_i64()).unwrap_or(1) as isize;
                CompiledOp::Concat { inputs, axis }
            }

            "Squeeze" => {
                let x = resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?;
                let axes = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    let name = &node.inputs[1];
                    if let Some(t) = weights.get(name) {
                        Some(StaticOrOperand::Static(
                            t.as_slice().iter().map(|&v| v as usize).collect(),
                        ))
                    } else {
                        Some(StaticOrOperand::Dynamic(resolve_op(
                            name,
                            weights,
                            &name_to_slot,
                            &mut act_reads,
                            node,
                        )?))
                    }
                } else {
                    node.attrs
                        .get("axes")
                        .and_then(|a| a.as_usize_vec())
                        .map(StaticOrOperand::Static)
                };
                CompiledOp::Squeeze { x, axes }
            }

            "Resize" => {
                let x = resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?;
                let mode = node
                    .attrs
                    .get("mode")
                    .and_then(|a| a.as_str())
                    .unwrap_or("nearest");
                let bilinear = mode == "linear" || mode == "bilinear";
                let scales = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    let name = &node.inputs[2];
                    if let Some(t) = weights.get(name) {
                        Some(StaticOrOperand::Static(t.as_slice().to_vec()))
                    } else {
                        Some(StaticOrOperand::Dynamic(resolve_op(
                            name,
                            weights,
                            &name_to_slot,
                            &mut act_reads,
                            node,
                        )?))
                    }
                } else {
                    None
                };
                let sizes = if node.inputs.len() > 3 && !node.inputs[3].is_empty() {
                    let name = &node.inputs[3];
                    if let Some(t) = weights.get(name) {
                        Some(StaticOrOperand::Static(t.as_slice().to_vec()))
                    } else {
                        Some(StaticOrOperand::Dynamic(resolve_op(
                            name,
                            weights,
                            &name_to_slot,
                            &mut act_reads,
                            node,
                        )?))
                    }
                } else {
                    None
                };
                CompiledOp::Resize {
                    x,
                    bilinear,
                    scales,
                    sizes,
                }
            }

            "Cast" | "Identity" => CompiledOp::Identity {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "Erf" => CompiledOp::Erf {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "Gelu" => CompiledOp::Gelu {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "HardSwish" => CompiledOp::HardSwish {
                x: resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?,
            },

            "Unsqueeze" => {
                let x = resolve_op(&node.inputs[0], weights, &name_to_slot, &mut act_reads, node)?;
                let axes = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    let name = &node.inputs[1];
                    if let Some(t) = weights.get(name) {
                        StaticOrOperand::Static(t.as_slice().iter().map(|&v| v as usize).collect())
                    } else {
                        StaticOrOperand::Dynamic(resolve_op(
                            name,
                            weights,
                            &name_to_slot,
                            &mut act_reads,
                            node,
                        )?)
                    }
                } else if let Some(a) = node.attrs.get("axes").and_then(|a| a.as_usize_vec()) {
                    StaticOrOperand::Static(a)
                } else {
                    StaticOrOperand::Static(vec![0])
                };
                CompiledOp::Unsqueeze { x, axes }
            }

            other => {
                return Err(OcrError::OperatorError {
                    op: other.to_string(),
                    msg: format!("Unsupported operator '{}' in node '{}'", other, node.name),
                });
            }
        };

        for &s in &act_reads {
            slot_ref_counts[s] += 1;
        }
        compiled_nodes.push(CompiledNode {
            op: compiled_op,
            out_slot,
            act_reads,
        });
    }

    slot_ref_counts[output_slot] += 1;

    Ok(CompiledPlan {
        nodes: compiled_nodes,
        num_slots,
        slot_ref_counts,
        input_slots,
        output_slot,
    })
}

fn pair_attr(node: &Node, key: &str, default: [usize; 2]) -> [usize; 2] {
    node.attrs
        .get(key)
        .and_then(|a| a.as_usize_vec())
        .filter(|v| v.len() >= 2)
        .map(|v| [v[0], v[1]])
        .unwrap_or(default)
}

fn quad_attr(node: &Node, key: &str, default: [usize; 4]) -> [usize; 4] {
    node.attrs
        .get(key)
        .and_then(|a| a.as_usize_vec())
        .filter(|v| v.len() >= 4)
        .map(|v| [v[0], v[1], v[2], v[3]])
        .unwrap_or(default)
}

fn parse_conv_common(node: &Node) -> Result<ConvCommon> {
    let strides = pair_attr(node, "strides", [1, 1]);
    let dilations = pair_attr(node, "dilations", [1, 1]);
    let group = group_attr(node)?;
    let same_upper = node
        .attrs
        .get("auto_pad")
        .and_then(|a| a.as_str())
        .is_some_and(|s| s == "SAME_UPPER");
    let pads = quad_attr(node, "pads", [0, 0, 0, 0]);
    let activation = match node.attrs.get("activation").and_then(|a| a.as_str()) {
        Some("Relu") => ConvActivation::Relu,
        Some("HardSigmoid") => ConvActivation::HardSigmoid {
            alpha: node
                .attrs
                .get("alpha")
                .and_then(|a| a.as_f32())
                .unwrap_or(0.2),
            beta: node
                .attrs
                .get("beta")
                .and_then(|a| a.as_f32())
                .unwrap_or(0.5),
        },
        Some("HardSwish") => ConvActivation::HardSwish,
        Some("Gelu") => ConvActivation::Gelu,
        _ => ConvActivation::None,
    };
    Ok(ConvCommon {
        strides,
        pads,
        same_upper,
        dilations,
        group,
        activation,
    })
}

fn resolve_reshape_dims(
    in_ndim: usize,
    in_numel: usize,
    in_shape: &[usize],
    target_shape: &[i64],
) -> Result<Vec<usize>> {
    let mut resolved_shape = Vec::with_capacity(target_shape.len());
    let mut infer_idx = None;
    let mut known_prod = 1usize;

    for (i, &s) in target_shape.iter().enumerate() {
        if s == -1 {
            if infer_idx.is_some() {
                return Err(OcrError::OperatorError {
                    op: "Reshape".into(),
                    msg: format!(
                        "at most one -1 dimension is allowed, got {:?}",
                        target_shape
                    ),
                });
            }
            infer_idx = Some(i);
            resolved_shape.push(0);
        } else if s == 0 {
            let orig_dim = *in_shape.get(i).ok_or_else(|| OcrError::OperatorError {
                op: "Reshape".into(),
                msg: format!(
                    "dimension 0 at index {} refers to input dim {} but the \
                     input has rank {} (shape {:?})",
                    i, i, in_ndim, in_shape
                ),
            })?;
            known_prod = known_prod.checked_mul(orig_dim).ok_or_else(|| {
                OcrError::OperatorError {
                    op: "Reshape".into(),
                    msg: format!("shape product overflows: {:?}", target_shape),
                }
            })?;
            resolved_shape.push(orig_dim);
        } else if s > 0 {
            let dim = s as usize;
            known_prod = known_prod.checked_mul(dim).ok_or_else(|| {
                OcrError::OperatorError {
                    op: "Reshape".into(),
                    msg: format!("shape product overflows: {:?}", target_shape),
                }
            })?;
            resolved_shape.push(dim);
        } else {
            return Err(OcrError::OperatorError {
                op: "Reshape".into(),
                msg: format!("invalid dimension {} in {:?}", s, target_shape),
            });
        }
    }

    if let Some(idx) = infer_idx {
        if known_prod == 0 || in_numel % known_prod != 0 {
            return Err(OcrError::OperatorError {
                op: "Reshape".into(),
                msg: format!(
                    "cannot infer the -1 dimension: {} elements are not divisible \
                     by the known product {} of {:?}",
                    in_numel, known_prod, target_shape
                ),
            });
        }
        resolved_shape[idx] = in_numel / known_prod;
    }

    Ok(resolved_shape)
}

/// Read the `group` attribute of `node` as a `usize`, rejecting zero and negatives.
fn group_attr(node: &Node) -> Result<usize> {
    let g = node
        .attrs
        .get("group")
        .and_then(|a| a.as_i64())
        .unwrap_or(1);
    usize::try_from(g)
        .ok()
        .filter(|&v| v >= 1)
        .ok_or_else(|| OcrError::OperatorError {
            op: node.op.clone(),
            msg: format!("node '{}' has an invalid `group` attribute: {g}", node.name),
        })
}

#[allow(clippy::too_many_arguments)]
fn compute_same_upper_pads(
    in_h: usize,
    in_w: usize,
    k_h: usize,
    k_w: usize,
    s_h: usize,
    s_w: usize,
    d_h: usize,
    d_w: usize,
) -> [usize; 4] {
    let eff_k_h = d_h * (k_h - 1) + 1;
    let eff_k_w = d_w * (k_w - 1) + 1;
    let out_h = in_h.div_ceil(s_h);
    let out_w = in_w.div_ceil(s_w);
    let pad_needed_h = ((out_h - 1) * s_h + eff_k_h).saturating_sub(in_h);
    let pad_needed_w = ((out_w - 1) * s_w + eff_k_w).saturating_sub(in_w);
    let pad_top = pad_needed_h / 2;
    let pad_bottom = pad_needed_h - pad_top;
    let pad_left = pad_needed_w / 2;
    let pad_right = pad_needed_w - pad_left;
    [pad_top, pad_left, pad_bottom, pad_right]
}

#[cfg(test)]
mod graph_opt_tests {
    use super::*;
    use crate::engine::graph::AttributeValue;
    use crate::engine::optimize::{fold_batch_norm_into_conv, try_fuse_hardswish};

    fn mknode(
        op: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[(&str, AttributeValue)],
    ) -> Node {
        Node {
            name: format!("{}_{}", op, outputs[0]),
            op: op.to_string(),
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            outputs: outputs.iter().map(|s| s.to_string()).collect(),
            attrs: attrs
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
        }
    }

    fn tensor(shape: &[usize], data: Vec<f32>) -> Tensor {
        Tensor::from_vec(shape, data).expect("valid tensor")
    }

    #[test]
    fn batch_norm_fold_matches_unfused_math() {
        let w = tensor(
            &[2, 1, 2, 2],
            vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -2.0],
        );
        let b = tensor(&[2], vec![0.5, -1.0]);
        let gamma = tensor(&[2], vec![2.0, 0.25]);
        let beta = tensor(&[2], vec![0.1, -0.2]);
        let mean = tensor(&[2], vec![1.0, -0.5]);
        let var = tensor(&[2], vec![4.0, 0.25]);
        let eps = 1e-5f32;

        let mut weights: HashMap<String, Tensor> = HashMap::new();
        for (k, t) in [
            ("w", &w),
            ("b", &b),
            ("gamma", &gamma),
            ("beta", &beta),
            ("mean", &mean),
            ("var", &var),
        ] {
            weights.insert(k.to_string(), t.clone());
        }

        let conv = mknode("Conv", &["x", "w", "b"], &["conv_out"], &[]);
        let bn = mknode(
            "BatchNormalization",
            &["conv_out", "gamma", "beta", "mean", "var"],
            &["y"],
            &[("epsilon", AttributeValue::Float(eps))],
        );

        let (w_key, b_key) =
            fold_batch_norm_into_conv(&conv, &bn, &mut weights).expect("fold should apply");
        let fw = weights.get(&w_key).expect("folded weight");
        let fb = weights.get(&b_key).expect("folded bias");

        for c in 0..2usize {
            let a = gamma.as_slice()[c] / (var.as_slice()[c] + eps).sqrt();
            for k in 0..4usize {
                let expected = w.as_slice()[c * 4 + k] * a;
                assert!(
                    (fw.as_slice()[c * 4 + k] - expected).abs() < 1e-6,
                    "weight mismatch at c={c} k={k}"
                );
            }
            let expected_b = (b.as_slice()[c] - mean.as_slice()[c]) * a + beta.as_slice()[c];
            assert!(
                (fb.as_slice()[c] - expected_b).abs() < 1e-6,
                "bias mismatch at c={c}"
            );
        }

        for &x in &[-3.0f32, -0.25, 0.0, 1.7, 8.0] {
            for c in 0..2usize {
                let pre = x * w.as_slice()[c * 4] + b.as_slice()[c];
                let unfused = (pre - mean.as_slice()[c]) / (var.as_slice()[c] + eps).sqrt()
                    * gamma.as_slice()[c]
                    + beta.as_slice()[c];
                let fused = x * fw.as_slice()[c * 4] + fb.as_slice()[c];
                assert!(
                    (unfused - fused).abs() < 1e-4,
                    "c={c} x={x}: unfused={unfused} fused={fused}"
                );
            }
        }
    }

    #[test]
    fn batch_norm_fold_creates_bias_when_conv_has_none() {
        let mut weights: HashMap<String, Tensor> = HashMap::new();
        weights.insert("w".to_string(), tensor(&[1, 1, 1, 1], vec![2.0]));
        weights.insert("gamma".to_string(), tensor(&[1], vec![1.0]));
        weights.insert("beta".to_string(), tensor(&[1], vec![0.0]));
        weights.insert("mean".to_string(), tensor(&[1], vec![0.0]));
        weights.insert("var".to_string(), tensor(&[1], vec![1.0]));

        let conv = mknode("Conv", &["x", "w"], &["conv_out"], &[]);
        let bn = mknode(
            "BatchNormalization",
            &["conv_out", "gamma", "beta", "mean", "var"],
            &["y"],
            &[("epsilon", AttributeValue::Float(0.0))],
        );
        let (w_key, b_key) =
            fold_batch_norm_into_conv(&conv, &bn, &mut weights).expect("fold should apply");
        assert_eq!(weights.get(&w_key).map(|t| t.numel()), Some(1));
        assert_eq!(weights.get(&b_key).map(|t| t.numel()), Some(1));
    }

    #[test]
    fn batch_norm_fold_rejects_non_constant_parameters() {
        let mut weights: HashMap<String, Tensor> = HashMap::new();
        weights.insert("w".to_string(), tensor(&[1, 1, 1, 1], vec![1.0]));
        weights.insert("beta".to_string(), tensor(&[1], vec![0.0]));
        weights.insert("mean".to_string(), tensor(&[1], vec![0.0]));
        weights.insert("var".to_string(), tensor(&[1], vec![1.0]));

        let conv = mknode("Conv", &["x", "w"], &["conv_out"], &[]);
        let bn = mknode(
            "BatchNormalization",
            &["conv_out", "gamma", "beta", "mean", "var"],
            &["y"],
            &[],
        );
        let before = weights.len();
        assert!(fold_batch_norm_into_conv(&conv, &bn, &mut weights).is_none());
        assert_eq!(weights.len(), before);
    }

    #[test]
    fn hardswish_fold_requires_matching_constants_and_same_operand() {
        let hs = mknode(
            "HardSigmoid",
            &["x"],
            &["hs_out"],
            &[
                ("alpha", AttributeValue::Float(1.0 / 6.0)),
                ("beta", AttributeValue::Float(0.5)),
            ],
        );
        let mul = mknode("Mul", &["hs_out", "x"], &["y"], &[]);

        let mut ok = HashMap::new();
        ok.insert("hs_out".to_string(), 1usize);
        let fused = try_fuse_hardswish(&hs, &mul, 0, &ok).expect("should fuse");
        assert_eq!(fused.op, "HardSwish");
        assert_eq!(fused.inputs, vec!["x".to_string()]);
        assert_eq!(fused.outputs, vec!["y".to_string()]);

        let mut multi = HashMap::new();
        multi.insert("hs_out".to_string(), 2usize);
        assert!(try_fuse_hardswish(&hs, &mul, 0, &multi).is_none());

        let hs_bad = mknode(
            "HardSigmoid",
            &["x"],
            &["hs_out"],
            &[
                ("alpha", AttributeValue::Float(0.25)),
                ("beta", AttributeValue::Float(0.5)),
            ],
        );
        assert!(try_fuse_hardswish(&hs_bad, &mul, 0, &ok).is_none());

        let mul_other = mknode("Mul", &["hs_out", "z"], &["y"], &[]);
        assert!(try_fuse_hardswish(&hs, &mul_other, 0, &ok).is_none());
    }

    #[test]
    fn hardswish_activation_matches_scalar_formula() {
        for i in -300..=300 {
            let x = i as f32 / 20.0;
            let expected = x * ((x + 3.0).clamp(0.0, 6.0) / 6.0);
            let got =
                crate::ops::conv2d::apply_conv_activation(x, crate::ops::ConvActivation::HardSwish);
            assert!(
                (got - expected).abs() < 1e-6,
                "x={x}: got={got} expected={expected}"
            );
        }
    }

    #[test]
    fn cls_graph_folds_batch_norm_and_hardswish() {
        let path = "models/PP-OCRv6_cls.safetensors";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let model = Model::load(path).expect("load cls model");
        let nodes = &model.graph().nodes;
        let count = |op: &str| nodes.iter().filter(|n| n.op == op).count();

        assert_eq!(count("BatchNormalization"), 0);
        assert_eq!(count("HardSwish"), 0);

        let hs_convs = nodes
            .iter()
            .filter(|n| {
                n.op == "Conv"
                    && n.attrs.get("activation").and_then(|a| a.as_str()) == Some("HardSwish")
            })
            .count();
        assert!(hs_convs >= 20);
        assert!(nodes.len() < 143 - 50);
    }

    #[test]
    fn batch_norm_fold_rewires_conv_weight_and_bias_slots() {
        let mut total = 0usize;
        for path in [
            "models/PP-OCRv6_cls.safetensors",
            "models/PP-OCRv6_small_rec.safetensors",
        ] {
            if !std::path::Path::new(path).exists() {
                continue;
            }
            let model = Model::load(path).expect("load model");
            let mut checked = 0usize;
            for n in model.graph().nodes.iter().filter(|n| n.op == "Conv") {
                let Some(w) = n.inputs.get(1) else { continue };
                if !w.ends_with("__bnfold_w") {
                    continue;
                }
                checked += 1;
                assert_eq!(n.inputs.len(), 3);
                let b = &n.inputs[2];
                assert!(b.ends_with("__bnfold_b"));
                assert!(model.weights().contains_key(w));
                assert!(model.weights().contains_key(b));
            }
            assert!(checked > 0);
            total += checked;
        }
        if std::path::Path::new("models/PP-OCRv6_cls.safetensors").exists() {
            assert!(total >= 20);
        }
    }

    #[test]
    fn load_rejects_malformed_graphs_instead_of_panicking() {
        for (label, graph_json) in [
            (
                "node with empty outputs",
                r#"{"inputs":["x"],"outputs":["y"],"nodes":[{"name":"n","op":"Add","inputs":["x"],"outputs":[]}]}"#,
            ),
            (
                "node with empty inputs",
                r#"{"inputs":["x"],"outputs":["y"],"nodes":[{"name":"n","op":"Relu","inputs":[],"outputs":["y"]}]}"#,
            ),
            (
                "graph with no inputs",
                r#"{"inputs":[],"outputs":["y"],"nodes":[{"name":"n","op":"Identity","inputs":["x"],"outputs":["y"]}]}"#,
            ),
            (
                "graph with no outputs",
                r#"{"inputs":["x"],"outputs":[],"nodes":[{"name":"n","op":"Identity","inputs":["x"],"outputs":["y"]}]}"#,
            ),
        ] {
            let path = write_model_with_graph(graph_json, &[(1usize, 0.5f32)]);
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Model::load(&path)));
            assert!(result.is_ok(), "{label}: Model::load must not panic");
            let err = match result.expect("no panic") {
                Ok(_) => panic!("{label} must be rejected"),
                Err(e) => e,
            };
            assert!(matches!(err, OcrError::ModelError(_)));
        }
    }

    #[test]
    fn load_accepts_a_well_formed_minimal_graph() {
        let path = write_model_with_graph(
            r#"{"inputs":["x"],"outputs":["y"],"nodes":[{"name":"n","op":"Relu","inputs":["x"],"outputs":["y"]}]}"#,
            &[(1usize, 0.5f32)],
        );
        let model = Model::load(&path).expect("well-formed graph must load");
        assert_eq!(model.graph().nodes.len(), 1);
        assert_eq!(model.graph().nodes[0].op, "Relu");
    }

    #[test]
    fn invalid_group_attribute_is_rejected() {
        for g in [-1i64, 0] {
            let node = Node {
                name: "bad".to_string(),
                op: "Conv".to_string(),
                inputs: vec!["x".to_string()],
                outputs: vec!["y".to_string()],
                attrs: HashMap::from([("group".to_string(), AttributeValue::Int(g))]),
            };
            let err = group_attr(&node).expect_err(&format!("group={g} must be rejected"));
            assert!(matches!(err, OcrError::OperatorError { .. }));
        }

        let ok = Node {
            name: "good".to_string(),
            op: "Conv".to_string(),
            inputs: vec!["x".to_string()],
            outputs: vec!["y".to_string()],
            attrs: HashMap::new(),
        };
        assert_eq!(group_attr(&ok).expect("no attribute -> 1"), 1);
        for g in [1i64, 2, 64] {
            let node = Node {
                attrs: HashMap::from([("group".to_string(), AttributeValue::Int(g))]),
                ..ok.clone()
            };
            assert_eq!(group_attr(&node).expect("valid group"), g as usize);
        }
    }

    fn write_model_with_graph(graph_json: &str, values: &[(usize, f32)]) -> std::path::PathBuf {
        let mut payload: Vec<u8> = Vec::new();
        for (_, v) in values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let header = format!(
            r#"{{"__metadata__":{{"format":"pt","graph":"{}"}},"w":{{"dtype":"F32","shape":[{}],"data_offsets":[0,{}]}}}}"#,
            graph_json.replace('"', "\\\""),
            values.len(),
            payload.len()
        );
        let mut hb = header.into_bytes();
        while hb.len() % 8 != 0 {
            hb.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&payload);

        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join("ppocr_model_tests");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join(format!(
            "m{}.safetensors",
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, out).expect("write temp model");
        path
    }

    #[test]
    fn rec_graph_folds_batch_norm() {
        let path = "models/PP-OCRv6_small_rec.safetensors";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let model = Model::load(path).expect("load rec model");
        let bn = model
            .graph()
            .nodes
            .iter()
            .filter(|n| n.op == "BatchNormalization")
            .count();
        assert_eq!(bn, 0);
    }

    #[test]
    fn packing_releases_fp32_matmul_originals() {
        let path = "models/PP-OCRv6_small_rec.safetensors";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let model = Model::load(path).expect("load rec model");
        assert!(
            model
                .transposed_matmul_weights
                .keys()
                .any(|k| k.contains("linear_8"))
        );
        let leaked: Vec<&String> = model
            .transposed_matmul_weights
            .keys()
            .filter(|k| model.weights.contains_key(*k))
            .collect();
        assert!(leaked.is_empty());

        let packed: Vec<String> = model.transposed_matmul_weights.keys().cloned().collect();
        assert!(!packed.is_empty());

        let before = model.weight_footprint_bytes();
        let mut quantized = Model::load(path).expect("load rec model");
        let head_name = model
            .transposed_matmul_weights
            .keys()
            .find(|k| k.contains("linear_8"))
            .cloned()
            .expect("rec head weight");
        let head_raw = model
            .weights
            .get(&head_name)
            .map(|t| t.numel() * std::mem::size_of::<f32>())
            .unwrap_or(0);
        let head_packed =
            model.transposed_matmul_weights[&head_name].numel() * std::mem::size_of::<f32>();

        quantized.quantize_matmul_weights();
        let after = quantized.weight_footprint_bytes();
        let head_int8 = quantized
            .quantized_matmul_weights
            .get(&head_name)
            .map(|q| q.data.len() + q.scales.len() * std::mem::size_of::<f32>())
            .unwrap_or(0);

        assert_eq!(head_raw, 0);
        assert!(head_int8 * 7 < head_packed * 2);
        assert!(after < before);
        assert!(after + 5 * 1024 * 1024 < before);
        assert!(quantized.transposed_matmul_weights.is_empty());
        for name in &packed {
            assert!(quantized.quantized_matmul_weights.contains_key(name));
            assert!(!quantized.weights.contains_key(name));
        }
    }

    #[test]
    fn conv1x1_residual_add_fuses_and_matches_unfused() {
        let x = Tensor::from_vec(
            &[1, 2, 2, 2],
            vec![0.5, -1.0, 2.0, 0.25, -0.5, 1.5, 0.0, 3.0],
        )
        .unwrap();
        let w = Tensor::from_vec(&[2, 2, 1, 1], vec![0.3, -0.4, 0.7, 0.2]).unwrap();
        let b = Tensor::from_vec(&[2], vec![0.1, -0.2]).unwrap();
        let s = Tensor::from_vec(&[2], vec![1.2, 0.8]).unwrap();

        let nodes = vec![
            Node {
                name: "skip_mul".to_string(),
                op: "Mul".to_string(),
                inputs: vec!["x".to_string(), "s".to_string()],
                outputs: vec!["r".to_string()],
                attrs: HashMap::new(),
            },
            Node {
                name: "conv1x1".to_string(),
                op: "Conv".to_string(),
                inputs: vec!["r".to_string(), "w".to_string(), "b".to_string()],
                outputs: vec!["c".to_string()],
                attrs: HashMap::new(),
            },
            Node {
                name: "res_add".to_string(),
                op: "Add".to_string(),
                inputs: vec!["c".to_string(), "x".to_string()],
                outputs: vec!["y".to_string()],
                attrs: HashMap::new(),
            },
        ];
        let graph = Graph {
            inputs: vec!["x".to_string()],
            outputs: vec!["y".to_string()],
            nodes,
        };
        let weights = HashMap::from([
            ("w".to_string(), w.clone()),
            ("b".to_string(), b.clone()),
            ("s".to_string(), s.clone()),
        ]);

        let model = Model::from_graph_and_weights(graph, weights).expect("build model");
        assert_eq!(model.graph().nodes.len(), 2);
        assert_eq!(model.graph().nodes[1].op, "Conv");
        assert_eq!(
            model.graph().nodes[1]
                .attrs
                .get("residual_input")
                .and_then(|a| a.as_str()),
            Some("x")
        );

        let fused_out = model.forward("x", x.clone()).expect("fused forward");
        let r = ops::mul(&x, &s).unwrap();
        let c = ops::conv2d(&r, &w, Some(&b), &Conv2dParams::default()).unwrap();
        let expected = ops::add(&c, &x).unwrap();

        for (&a, &e) in fused_out.as_slice().iter().zip(expected.as_slice()) {
            assert!((a - e).abs() < 1e-5, "got {a}, want {e}");
        }
    }
}
