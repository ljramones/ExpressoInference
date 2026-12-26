//! gemv-compare harness (ExpressoInference Phase 3; scratch builds only, not part of Magnitude):
//! per-shape single-row GEMV timing of Magnitude's Metal `dense` projection on real GGUF weights.
//!
//! Subjects (Llama 3.x 8B Q4_K_M tensors, read straight from the GGUF file, so no model family
//! check applies): `project_rows` (the plain `dense` projection, single, M = 1) at each tensor's
//! shape and quant type, and `dense_expand` (what Magnitude runs for ffn_gate + ffn_up: the paired
//! GEMV with the RMS-norm prologue and SiLU*mul epilogue) for the fused gate+up.
//!
//! Cold: a subject's rotation is every layer's tensor of its name and type, repeated as whole
//! device copies until it holds >= --cold-bytes (default 256 MiB) of distinct GGUF bytes; a pass
//! calls each argument set once, in order. With SEISMIC_POINT_SERIAL set (the scratch patch in
//! seismic/runtime/src/native/point.rs) every call writes the first call's result, so the calls
//! are serialized with a buffer barrier between them: one GEMV in flight. Unset, they run
//! concurrently (Magnitude's own survey). A sample is one submission of `passes` passes (at least
//! --min-calls calls), timed on the device; a measurement is the median of --samples samples
//! (us per call). Measurements repeat until two consecutive ones agree within 1% (at most
//! --max-repeats). Prints one JSON line per subject and configuration.
//!
//!   metal_gemv --model GGUF [--subjects a,b] [--cold-bytes B] [--max-layers L] [--samples S]
//!              [--max-repeats R] [--min-calls C] [--warmup-seconds W] [--set NAME=V,..]
//!              [--sweep "NAME=a,b;NAME=c,d"]   (a launch's parameter: @L:NAME)

use magnitude_ggml::Encoding;
use magnitude_kernels::{dense_expand, project_rows};
use seismic::measure::{Pending, Work};
use seismic::{BackendName, Device, Element, GgufScales, KernelPoint, NativeSpecialization, OperandRecipe, Tensor};
use std::collections::BTreeMap;
use std::io::{BufReader, Read, Seek, SeekFrom};

const GGML_Q4_K: u32 = 12;
const GGML_Q6_K: u32 = 14;

// ---------------------------------------------------------------------------------------------
// Minimal GGUF (v2/v3) reader: tensor infos and the data section's start.

struct GgufTensor {
    name: String,
    dims: Vec<u64>,
    kind: u32,
    offset: u64,
}

struct Gguf {
    path: std::path::PathBuf,
    data_start: u64,
    tensors: Vec<GgufTensor>,
}

fn read_n<R: Read, const N: usize>(r: &mut R) -> [u8; N] {
    let mut b = [0u8; N];
    r.read_exact(&mut b).expect("GGUF read");
    b
}
fn read_u32<R: Read>(r: &mut R) -> u32 {
    u32::from_le_bytes(read_n::<R, 4>(r))
}
fn read_u64<R: Read>(r: &mut R) -> u64 {
    u64::from_le_bytes(read_n::<R, 8>(r))
}
fn read_string<R: Read>(r: &mut R) -> String {
    let n = read_u64(r) as usize;
    let mut v = vec![0u8; n];
    r.read_exact(&mut v).expect("GGUF string");
    String::from_utf8_lossy(&v).into_owned()
}
/// Skip a metadata value of type `t`; an integer scalar's value is returned.
fn skip_value<R: Read>(r: &mut R, t: u32) -> Option<u64> {
    match t {
        0 | 1 | 7 => Some(read_n::<R, 1>(r)[0] as u64),
        2 | 3 => Some(u16::from_le_bytes(read_n::<R, 2>(r)) as u64),
        4 | 5 => Some(read_u32(r) as u64),
        6 => {
            read_u32(r);
            None
        }
        10 | 11 => Some(read_u64(r)),
        12 => {
            read_u64(r);
            None
        }
        8 => {
            read_string(r);
            None
        }
        9 => {
            let (element, n) = (read_u32(r), read_u64(r));
            for _ in 0..n {
                skip_value(r, element);
            }
            None
        }
        other => panic!("GGUF metadata type {other}"),
    }
}

impl Gguf {
    fn open(path: &std::path::Path) -> Self {
        let mut r = BufReader::with_capacity(1 << 20, std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())));
        assert_eq!(&read_n::<_, 4>(&mut r), b"GGUF", "not a GGUF file");
        let version = read_u32(&mut r);
        assert!(version == 2 || version == 3, "GGUF version {version}");
        let (n_tensors, n_kv) = (read_u64(&mut r), read_u64(&mut r));
        let mut alignment = 32u64;
        for _ in 0..n_kv {
            let key = read_string(&mut r);
            let t = read_u32(&mut r);
            let value = skip_value(&mut r, t);
            if key == "general.alignment" {
                alignment = value.expect("an integer alignment");
            }
        }
        let tensors = (0..n_tensors)
            .map(|_| {
                let name = read_string(&mut r);
                let rank = read_u32(&mut r);
                let dims = (0..rank).map(|_| read_u64(&mut r)).collect();
                let kind = read_u32(&mut r);
                let offset = read_u64(&mut r);
                GgufTensor { name, dims, kind, offset }
            })
            .collect();
        let at = r.stream_position().expect("GGUF position");
        Self { path: path.to_owned(), data_start: at.div_ceil(alignment) * alignment, tensors }
    }

    fn bytes(&self, t: &GgufTensor) -> Vec<u8> {
        let mut f = std::fs::File::open(&self.path).expect("GGUF reopen");
        f.seek(SeekFrom::Start(self.data_start + t.offset)).expect("GGUF seek");
        let mut v = vec![0u8; tensor_bytes(t) as usize];
        f.read_exact(&mut v).expect("GGUF tensor bytes");
        v
    }
}

fn tensor_bytes(t: &GgufTensor) -> u64 {
    let (block, bytes) = match t.kind {
        GGML_Q4_K => (256, 144),
        GGML_Q6_K => (256, 210),
        other => panic!("{}: GGML type {other} not handled", t.name),
    };
    t.dims.iter().product::<u64>() / block * bytes
}

// ---------------------------------------------------------------------------------------------

fn encoding(kind: u32) -> Encoding {
    match kind {
        GGML_Q4_K => Encoding::Q4K,
        GGML_Q6_K => Encoding::Q6K,
        other => panic!("GGML type {other}"),
    }
}
fn type_name(kind: u32) -> &'static str {
    if kind == GGML_Q4_K { "q4_K" } else { "q6_K" }
}
fn gguf_source(kind: u32) -> Element {
    Element::gguf_packet_source(encoding(kind), GgufScales::Own).expect("a GGUF source")
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn normal(&mut self) -> f32 {
        let u = ((self.next() >> 11) as f64 / (1u64 << 53) as f64).max(1e-300);
        let v = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }
}

fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn tensor(device: &Device, element: Element, shape: &[u64], bytes: &[u8]) -> Tensor {
    Tensor::from_host(&seismic::Charges::tally(device), element, shape, bytes).expect("a device tensor")
}
fn f32_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    tensor(device, Element::f32(), shape, &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
}
fn bf16_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    tensor(device, Element::bf16(), shape, &values.iter().flat_map(|v| bf16_bits(*v).to_le_bytes()).collect::<Vec<_>>())
}
fn i32_tensor(device: &Device, shape: &[u64], values: &[i32]) -> Tensor {
    tensor(device, Element::i32(), shape, &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
}

/// Every parameter: the declaration's (`NAME=V`), then each launch's (`@L:NAME=V`, L its ordinal).
fn config_text(spec: &NativeSpecialization) -> String {
    let top = spec.params().iter().map(|(k, v)| format!("{k}={v}"));
    let launch = spec.launch_params().iter().map(|((l, k), v)| format!("@{l}:{k}={v}"));
    top.chain(launch).collect::<Vec<_>>().join(",")
}

/// `NAME` sets a declaration parameter, `@L:NAME` launch L's.
fn with_named(spec: NativeSpecialization, name: &str, value: u64) -> NativeSpecialization {
    match name.strip_prefix('@').and_then(|rest| rest.split_once(':')) {
        Some((launch, key)) => spec.with_launch_param(launch.parse().expect("@L:NAME"), key.to_owned(), value),
        None => spec.with_param(name.to_owned(), value),
    }
}

fn apply(spec: &NativeSpecialization, set: &[(String, u64)]) -> NativeSpecialization {
    set.iter().fold(spec.clone(), |s, (k, v)| with_named(s, k, *v))
}

fn parse_set(text: &str) -> Vec<(String, u64)> {
    text.split(',')
        .filter(|s| !s.is_empty())
        .map(|kv| {
            let (k, v) = kv.split_once('=').expect("NAME=V");
            (k.to_owned(), v.parse().expect("an integer value"))
        })
        .collect()
}

/// The configurations of a sweep: every combination of the listed values over `default`.
fn sweep(default: &NativeSpecialization, text: &str) -> Vec<NativeSpecialization> {
    let mut out = vec![default.clone()];
    for axis in text.split(';').filter(|s| !s.is_empty()) {
        let (name, values) = axis.split_once('=').expect("NAME=a,b");
        let values: Vec<u64> = values.split(',').map(|v| v.parse().expect("an integer")).collect();
        out = out.iter().flat_map(|s| values.iter().map(move |v| with_named(s.clone(), name, *v))).collect();
    }
    out
}

struct Options {
    warmup_seconds: f64,
    samples: usize,
    max_repeats: usize,
    min_calls: usize,
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// One measurement: the median over `samples` submissions of us per call.
fn measurement(point: &KernelPoint, calls: usize, passes: usize, samples: usize) -> f64 {
    median(
        (0..samples)
            .map(|_| {
                let pending = Work::submit(point, passes).expect("a submission");
                pending.seconds().expect("device seconds") * 1e6 / (passes * calls) as f64
            })
            .collect(),
    )
}

/// Measurements until two consecutive agree within 1%: (last, previous, repeats, agreed).
fn stable(point: &KernelPoint, calls: usize, passes: usize, o: &Options) -> (f64, f64, usize, bool) {
    let mut last = measurement(point, calls, passes, o.samples);
    let mut repeats = 1;
    loop {
        let next = measurement(point, calls, passes, o.samples);
        repeats += 1;
        let agreed = (next - last).abs() / (0.5 * (next + last)) <= 0.01;
        if agreed || repeats >= o.max_repeats {
            return (next, last, repeats, agreed);
        }
        last = next;
    }
}

/// A subject's formed configurations: each kernel's point over the rotation.
type Former<'a> = Box<dyn Fn(&NativeSpecialization) -> Option<KernelPoint> + 'a>;

#[allow(clippy::too_many_arguments)]
fn run_subject(
    label: &str,
    entry: &str,
    kind: u32,
    n: u64,
    k: u64,
    layers: usize,
    calls: usize,
    call_bytes: u64,
    resident_bytes: u64,
    default: &NativeSpecialization,
    set: &[(String, u64)],
    sweep_text: Option<&str>,
    form: Former<'_>,
    o: &Options,
) {
    let passes = o.min_calls.div_ceil(calls).max(1);
    let serial = std::env::var_os("SEISMIC_POINT_SERIAL").is_some();
    let chosen = apply(default, set);
    let mut timed: Vec<(&str, NativeSpecialization)> = vec![("default", chosen.clone())];
    if let Some(text) = sweep_text {
        // One measurement of each formable configuration, then the fastest timed in full.
        let mut best: Option<(f64, NativeSpecialization)> = None;
        let configs = sweep(&chosen, text);
        let count = configs.len();
        let mut formed = 0usize;
        for spec in configs {
            let Some(point) = form(&spec) else { continue };
            formed += 1;
            measurement(&point, calls, passes, 1);
            let us = measurement(&point, calls, passes, o.samples);
            eprintln!("sweep {label} {us:.3} us {}", config_text(&spec));
            if best.as_ref().is_none_or(|(b, _)| us < *b) {
                best = Some((us, spec));
            }
        }
        eprintln!("sweep {label}: {formed} of {count} configurations formed");
        if let Some((_, spec)) = best {
            if spec != chosen {
                timed.push(("sweep_best", spec));
            }
        }
    }
    for (choice, spec) in timed {
        let point = form(&spec).unwrap_or_else(|| panic!("{label}: configuration {} not formed", config_text(&spec)));
        // Warm-up: compile, first use, then submissions for --warmup-seconds (clocks up).
        let started = std::time::Instant::now();
        measurement(&point, calls, passes, 2);
        while started.elapsed().as_secs_f64() < o.warmup_seconds {
            measurement(&point, calls, passes, 1);
        }
        let (us, prev, repeats, agreed) = stable(&point, calls, passes, o);
        println!(
            "{{\"engine\":\"magnitude\",\"subject\":\"{label}\",\"entry\":\"{entry}\",\"type\":\"{}\",\"n\":{n},\"k\":{k},\"m\":1,\
\"choice\":\"{choice}\",\"config\":\"{}\",\"serial\":{serial},\"layers\":{layers},\"calls_per_pass\":{calls},\"passes_per_sample\":{passes},\
\"cycled_gguf_bytes\":{},\"gguf_bytes_per_call\":{call_bytes},\"resident_bytes_per_call\":{resident_bytes},\"samples\":{},\
\"us\":{us:.4},\"gbps\":{:.2},\"us_previous\":{prev:.4},\"repeats\":{repeats},\"agreed_1pct\":{agreed}}}",
            type_name(kind),
            config_text(&spec),
            call_bytes * calls as u64,
            o.samples,
            call_bytes as f64 / us / 1e3,
        );
    }
}

fn pr_args<'a>(source: &'a Tensor, weight: &'a Tensor, empty: &'a Tensor) -> project_rows::Args<'a> {
    project_rows::Args { source, weight, weight_scale: empty, weight_bound: empty }
}

fn de_args<'a>(
    residual: &'a Tensor,
    norm: &'a Tensor,
    gate: &'a Tensor,
    up: &'a Tensor,
    out_rows: &'a Tensor,
    empty: &'a Tensor,
    no_limit: &'a Tensor,
) -> dense_expand::Args<'a> {
    dense_expand::Args {
        residual,
        norm,
        gate_weight: gate,
        up_weight: up,
        out_rows,
        eps: 1e-5,
        activation: 0,
        gate_scale: empty,
        up_scale: empty,
        gate_bound: empty,
        up_bound: empty,
        glu_limit: no_limit,
    }
}

fn arguments() -> BTreeMap<String, String> {
    let words = std::env::args().skip(1).collect::<Vec<_>>();
    words.chunks(2).map(|p| (p[0].trim_start_matches("--").to_owned(), p.get(1).cloned().unwrap_or_default())).collect()
}

fn main() {
    seismic::threads::main("metal-gemv", start)
}

const SUBJECTS: [(&str, &str, u32); 11] = [
    ("attn_q", "attn_q.weight", GGML_Q4_K),
    ("attn_output", "attn_output.weight", GGML_Q4_K),
    ("attn_k", "attn_k.weight", GGML_Q4_K),
    ("attn_v_q4k", "attn_v.weight", GGML_Q4_K),
    ("attn_v_q6k", "attn_v.weight", GGML_Q6_K),
    ("ffn_gate", "ffn_gate.weight", GGML_Q4_K),
    ("ffn_up", "ffn_up.weight", GGML_Q4_K),
    ("ffn_gate_up_fused", "ffn_gate.weight", GGML_Q4_K),
    ("ffn_down_q4k", "ffn_down.weight", GGML_Q4_K),
    ("ffn_down_q6k", "ffn_down.weight", GGML_Q6_K),
    ("output", "output.weight", GGML_Q6_K),
];

fn start() {
    let a = arguments();
    let model = std::path::PathBuf::from(a.get("model").expect("--model GGUF is required"));
    let cold_bytes: u64 = a.get("cold-bytes").map_or(256 << 20, |v| v.parse().expect("--cold-bytes"));
    let max_layers: usize = a.get("max-layers").map_or(usize::MAX, |v| v.parse().expect("--max-layers"));
    let o = Options {
        warmup_seconds: a.get("warmup-seconds").map_or(2.0, |v| v.parse().expect("--warmup-seconds")),
        samples: a.get("samples").map_or(9, |v| v.parse().expect("--samples")),
        max_repeats: a.get("max-repeats").map_or(6, |v| v.parse().expect("--max-repeats")),
        min_calls: a.get("min-calls").map_or(64, |v| v.parse().expect("--min-calls")),
    };
    let set = a.get("set").map(|s| parse_set(s)).unwrap_or_default();
    let sweep_text = a.get("sweep").map(String::as_str);
    let wanted: Vec<String> = a.get("subjects").map_or_else(
        || SUBJECTS.iter().map(|s| s.0.to_owned()).collect(),
        |s| s.split(',').map(str::to_owned).collect(),
    );
    for w in &wanted {
        assert!(SUBJECTS.iter().any(|s| s.0 == w), "unknown subject {w}");
    }

    let gguf = Gguf::open(&model);
    let device = seismic::Devices::discover(&[]).expect("devices").open_backend(BackendName::Metal).expect("the Metal device");
    let charges = seismic::Charges::tally(&device);
    let layout = device.backend().resident_layout();
    let empty = f32_tensor(&device, &[0], &[]);
    let no_limit = i32_tensor(&device, &[0, 0], &[]);
    let mut rng = Rng(0x5eed);
    eprintln!("metal-gemv: model {} ({} tensors), cold bytes {cold_bytes}, layout {layout:?}", model.display(), gguf.tensors.len());

    for &(label, suffix, kind) in SUBJECTS.iter().filter(|s| wanted.iter().any(|w| w == s.0)) {
        let fused = label == "ffn_gate_up_fused";
        let pick = |suffix: &str| -> Vec<&GgufTensor> {
            let mut v: Vec<(usize, &GgufTensor)> = gguf
                .tensors
                .iter()
                .filter(|t| t.kind == kind)
                .filter_map(|t| {
                    if t.name == suffix {
                        return Some((0, t));
                    }
                    let rest = t.name.strip_prefix("blk.")?;
                    let (layer, name) = rest.split_once('.')?;
                    (name == suffix).then(|| layer.parse::<usize>().ok().map(|l| (l, t))).flatten()
                })
                .collect();
            v.sort_by_key(|(l, _)| *l);
            v.into_iter().map(|(_, t)| t).take(max_layers).collect()
        };
        let first = pick(suffix);
        assert!(!first.is_empty(), "{label}: no {} tensor named {suffix} in {}", type_name(kind), model.display());
        let second = if fused { pick("ffn_up.weight") } else { Vec::new() };
        assert!(!fused || second.len() == first.len(), "{label}: gate and up layers differ");
        let (k, n) = (first[0].dims[0], first[0].dims[1]);
        for t in first.iter().chain(&second) {
            assert_eq!((t.dims[0], t.dims[1]), (k, n), "{}: shape differs", t.name);
        }
        let source = gguf_source(kind);
        let element = source.converted(layout, OperandRecipe::Rounded).expect("a Metal resident layout");
        let repack = |t: &&GgufTensor| element.repack_host(source, &[n, k], &gguf.bytes(t)).expect("repack");
        let per_call: u64 = tensor_bytes(first[0]) * if fused { 2 } else { 1 };
        let layer_bytes = per_call * first.len() as u64;
        let rounds = cold_bytes.div_ceil(layer_bytes).max(1) as usize;
        // Every round's tensors are device copies of their own: distinct bytes.
        let packed: Vec<(Vec<u8>, Option<Vec<u8>>)> =
            first.iter().zip(second.iter().map(Some).chain(std::iter::repeat(None))).map(|(g, u)| (repack(g), u.map(|u| repack(u)))).collect();
        let resident = packed[0].0.len() as u64 + packed[0].1.as_ref().map_or(0, |u| u.len() as u64);
        let weights: Vec<(Tensor, Option<Tensor>)> = (0..rounds)
            .flat_map(|_| packed.iter())
            .map(|(g, u)| (tensor(&device, element, &[n, k], g), u.as_ref().map(|u| tensor(&device, element, &[n, k], u))))
            .collect();
        drop(packed);
        let calls = weights.len();
        let x: Vec<f32> = (0..k).map(|_| rng.normal()).collect();
        let statics_of = |offered: &seismic::OnDevice, values: &[(&str, u64)]| -> NativeSpecialization {
            values
                .iter()
                .filter(|(name, _)| offered.implementation().statics.iter().any(|d| d == name))
                .fold(NativeSpecialization::new(), |s, (name, v)| s.with_static(*name, *v))
        };
        if !fused {
            let source_rows = bf16_tensor(&device, &[1, k], &x);
            let elements = || project_rows::Elements { A: Element::bf16(), W: element, Y: Element::f32() };
            let offered = seismic::generated::native_offered::<project_rows::Entry>(&device, project_rows::native_entry_with(elements()).elements())
                .expect("offered")
                .expect("a Metal project_rows");
            let statics = statics_of(&offered, &[("G", 1), ("K", k), ("N", n), ("WS", 0), ("WB", 0)]);
            let default = offered.default_specialization(&statics).expect("a default configuration");
            let args = |w| pr_args(&source_rows, w, &empty);
            // Sanity: the default's result is finite and not all zero.
            let kernel = project_rows::native_for_device_with(&device, elements(), &apply(&default, &set)).expect("the default kernel");
            let y = kernel.call(&charges, args(&weights[0].0)).expect("a call").value.read_to_host().expect("read");
            let y: Vec<f32> = y.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            assert!(y.iter().all(|v| v.is_finite()) && y.iter().any(|v| *v != 0.0), "{label}: result not finite or all zero");
            let form: Former<'_> = Box::new(|spec| {
                let kernel = project_rows::native_for_device_with(&device, elements(), spec).ok()?;
                kernel.point(&charges, weights.iter().map(|(w, _)| args(w)).collect()).ok()
            });
            run_subject(label, "project_rows", kind, n, k, first.len(), calls, per_call, resident, &default, &set, sweep_text, form, &o);
        } else {
            let residual = f32_tensor(&device, &[1, k], &x);
            let norm = bf16_tensor(&device, &[k], &vec![1.0f32; k as usize]);
            let out_rows = i32_tensor(&device, &[1], &[0]);
            let elements = || dense_expand::Elements { NW: Element::bf16(), GW: element, UW: element, A: Element::bf16() };
            let offered = seismic::generated::native_offered::<dense_expand::Entry>(&device, dense_expand::native_entry_with(elements()).elements())
                .expect("offered")
                .expect("a Metal dense_expand");
            let statics = statics_of(
                &offered,
                &[("H", k), ("PT", 1), ("NM", k), ("F", n), ("GS", 0), ("US", 0), ("GB", 0), ("UB", 0), ("LB", 0)],
            );
            let default = offered.default_specialization(&statics).expect("a default configuration");
            let args = |g, u| de_args(&residual, &norm, g, u, &out_rows, &empty, &no_limit);
            let form: Former<'_> = Box::new(|spec| {
                let kernel = dense_expand::native_for_device_with(&device, elements(), spec).ok()?;
                kernel.point(&charges, weights.iter().map(|(g, u)| args(g, u.as_ref().unwrap())).collect()).ok()
            });
            run_subject(label, "dense_expand", kind, n, k, first.len(), calls, per_call, resident, &default, &set, sweep_text, form, &o);
        }
    }
}
