mod memory_instrumenter;

use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use memory_instrumenter::{instrument_module, InstrumentationOptions, InstrumentationReport};
use serde::{Deserialize, Serialize, Serializer};
use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use subprocess::{Capture as CapturedOutput, Exec, Redirection};
use walrus::ir::{BinaryOp, Value};
use walrus::{ConstExpr, ExportItem, FunctionBuilder, ImportKind, Module, RefType, ValType};

const MARK_EXHAUSTED: &str = "__wbmc_replay_input_exhausted";
const MARK_TYPE: &str = "__wbmc_replay_type_mismatch";
const MARK_UNSUPPORTED: &str = "__wbmc_replay_unsupported_import";
const SHARED_INPUT_EXHAUSTED: &str = "__seewasm_adapter_input_exhausted";
const SHARED_INPUT_EXHAUSTED_EXIT: i32 = 86;
const REACH_FRAMES: &[&str] = &["__assert_fail", "reach_error", "abort"];
const RZ_CLASSES: &[&str] = &[
    "oob",
    "uaf",
    "stack_uar",
    "low_addr",
    "double_free",
    "invalid_free",
    "leak",
];

#[derive(Parser)]
#[command(about = "Replay ESBMC counterexamples on the original WebAssembly program")]
struct SingleArgs {
    wasm: PathBuf,
    #[arg(long)]
    log: PathBuf,
    #[arg(skip)]
    name: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
struct Input {
    kind: String,
    bits: u64,
    nbits: u32,
    line: u32,
}

#[derive(Clone, Debug, Default, Serialize)]
struct ReplayResult {
    case: String,
    result: String,
    property: String,
    #[serde(skip_serializing)]
    inputs: usize,
    #[serde(serialize_with = "serialize_seconds")]
    seconds: f64,
    exit_code: Option<i32>,
    trap: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    detail: String,
    #[serde(skip_serializing)]
    artifacts: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    no_slice_runs: Vec<NoSliceRun>,
}

#[derive(Clone, Debug, Serialize)]
struct NoSliceRun {
    attempt: usize,
    result: String,
    stdin_hex: String,
    exit_code: Option<i32>,
}

#[derive(Serialize)]
struct ReplayRecord<'a> {
    #[serde(flatten)]
    result: &'a ReplayResult,
    input_values: Vec<Input>,
    stdin_hex: String,
    execution_log: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    instrumentation: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    noslice_logs: Vec<String>,
}

impl ReplayResult {
    fn new(case: &str) -> Self {
        Self {
            case: case.to_owned(),
            result: "ERROR".to_owned(),
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
enum PropertyKind {
    None,
    Reachability,
    Memory,
    ModelLimit,
    Other,
}

impl PropertyKind {
    fn as_str(self) -> &'static str {
        self.into()
    }
}

type MemoryInstrumentation<'a> =
    dyn Fn(&mut Module, &SingleArgs) -> Result<Option<InstrumentationReport>> + 'a;

fn main() {
    let code = match cmd_single(SingleArgs::parse(), &instrument_wasm) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("error: {error:#}");
            2
        }
    };
    std::process::exit(code);
}

fn expected_mem_classes(text: &str) -> Option<BTreeSet<&'static str>> {
    let mappings: &[(&str, &[&str])] = &[
        ("use after free", &["uaf", "oob"]),
        ("invalidated dynamic object", &["uaf", "stack_uar"]),
        ("use after return", &["oob", "stack_uar"]),
        ("invalid or double free", &["double_free", "invalid_free"]),
        ("invalid free", &["double_free", "invalid_free"]),
        ("double free", &["double_free", "invalid_free"]),
        ("memory not cleaned up", &["leak"]),
        ("forgotten memory", &["leak"]),
        ("null or low-address", &["low_addr"]),
        ("NULL pointer", &["low_addr"]),
        ("array bounds violated", &["oob"]),
        ("heap overflow", &["oob"]),
        ("out of bounds", &["oob"]),
        ("invalid pointer", &["oob", "uaf", "low_addr"]),
    ];
    mappings
        .iter()
        .find(|(needle, _)| text.contains(needle))
        .map(|(_, classes)| classes.iter().copied().collect())
}

fn memory_class_matches(expected: &BTreeSet<&str>, actual: &str) -> bool {
    let dereference = ["oob", "uaf", "stack_uar", "low_addr"];
    expected.contains(actual)
        || (dereference.contains(&actual)
            && dereference.iter().any(|class| expected.contains(class)))
}

fn parse_property(log: &str) -> (PropertyKind, String) {
    let Some(rest) = latest_solver_run(log)
        .rsplit_once("Violated property:\n")
        .map(|(_, rest)| rest)
    else {
        return (PropertyKind::None, String::new());
    };
    let block = rest.split("\n\n").next().unwrap_or(rest);
    let mut lines = block
        .lines()
        .map(str::trim)
        .take_while(|line| !line.starts_with("** Results:") && !line.starts_with("VERIFICATION "))
        .filter(|line| !line.is_empty() && !line.starts_with("CWE:"));
    let location = lines.next().unwrap_or("");
    let function = token_after(location, "function ").unwrap_or("");
    let text = lines.collect::<Vec<_>>().join(" | ");
    if function == "wbmc___assert_fail" {
        return (PropertyKind::Reachability, text);
    }
    let full = if function.is_empty() {
        text.clone()
    } else {
        format!("{function}: {text}")
    };
    if text.contains("heap_size < WBMC_HEAP_SLOTS")
        || text.contains("stack_size < WBMC_STACK_SLOTS")
        || text.contains("stack_depth < ")
    {
        return (PropertyKind::ModelLimit, full);
    }
    if expected_mem_classes(&text).is_some() {
        return (PropertyKind::Memory, full);
    }
    (PropertyKind::Other, full)
}

fn token_after<'a>(text: &'a str, marker: &str) -> Option<&'a str> {
    text.split_once(marker)
        .map(|(_, suffix)| suffix.split_whitespace().next().unwrap_or(""))
}

fn parse_inputs(log: &str) -> Vec<Input> {
    let mut lines = latest_solver_run(log)
        .lines()
        .take_while(|line| {
            let line = line.trim();
            line != "Violated property:" && !line.starts_with("** Results:")
        })
        .peekable();
    let mut inputs = Vec::new();
    while let Some(header) = lines.next() {
        if !header.starts_with("State ") || !header.contains(" file ") {
            continue;
        }
        let line = token_after(header, " line ")
            .and_then(|value| value.parse::<u32>().ok())
            .unwrap_or(0);
        let function = token_after(header, " function ").unwrap_or("");
        let wrapper_kind = function.strip_prefix("wbmc___VERIFIER_nondet_");
        while lines.peek().is_some_and(|line| line.starts_with("---")) {
            lines.next();
        }
        while lines.peek().is_some_and(|line| {
            !line.trim().is_empty() && (wrapper_kind.is_some() || !line.starts_with("State "))
        }) {
            let assignment = lines.next().unwrap();
            if let Some((var, rhs)) = assignment.trim().split_once(" = ") {
                let kind = match (var, wrapper_kind) {
                    ("r", Some(kind)) => Some(kind),
                    ("__wbmc_input_int", None) => Some("int"),
                    _ => None,
                };
                if let Some(kind) = kind {
                    let (bits, nbits) = assign_bits(rhs);
                    inputs.push(Input {
                        kind: kind.to_owned(),
                        bits,
                        nbits,
                        line,
                    });
                }
            }
        }
    }
    inputs
}

fn inputs_to_stdin(inputs: &[Input]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for input in inputs {
        let width = match input.kind.as_str() {
            "char" | "uchar" | "bool" => 1,
            "short" | "ushort" => 2,
            "int" | "uint" | "long" | "ulong" | "float" => 4,
            "double" | "ulonglong" => 8,
            kind => bail!("unsupported nondeterministic input type {kind}"),
        };
        bytes.extend_from_slice(&input.bits.to_le_bytes()[..width]);
    }
    Ok(bytes)
}

fn assign_bits(rhs: &str) -> (u64, u32) {
    if let Some(open) = rhs.rfind(" (") {
        if rhs.ends_with(')') {
            let candidate: String = rhs[open + 2..rhs.len() - 1]
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .collect();
            if !candidate.is_empty() && candidate.chars().all(|c| c == '0' || c == '1') {
                let bits = u64::from_str_radix(&candidate, 2).unwrap_or(0);
                return (bits, candidate.len() as u32);
            }
        }
    }
    (parse_integer(rhs.trim()).unwrap_or(0) as u32 as u64, 32)
}

fn parse_integer(text: &str) -> Option<i128> {
    let (negative, body) = text
        .strip_prefix('-')
        .map(|body| (true, body))
        .unwrap_or((false, text));
    let (radix, digits) = match body.get(..2) {
        Some("0x" | "0X") => (16, &body[2..]),
        Some("0b" | "0B") => (2, &body[2..]),
        Some("0o" | "0O") => (8, &body[2..]),
        _ => (10, body),
    };
    let value = i128::from_str_radix(digits, radix).ok()?;
    Some(if negative { -value } else { value })
}

fn mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

fn extend_bits(input: &Input, width: u32) -> u64 {
    if input.nbits >= width {
        return input.bits & mask(width);
    }
    let signed = matches!(input.kind.as_str(), "int" | "long" | "short" | "char");
    if signed && input.nbits > 0 && input.bits & (1u64 << (input.nbits - 1)) != 0 {
        (input.bits | !mask(input.nbits)) & mask(width)
    } else {
        input.bits & mask(width)
    }
}

fn build_harness(module: &Module, inputs: &[Input]) -> Module {
    let mut harness = Module::default();
    let index =
        harness
            .globals
            .add_local(ValType::I32, true, false, ConstExpr::Value(Value::I32(0)));
    let [exhausted, mismatch, unsupported] =
        [MARK_EXHAUSTED, MARK_TYPE, MARK_UNSUPPORTED].map(|name| {
            let mut function = FunctionBuilder::new(&mut harness.types, &[], &[]);
            function.name(name.to_owned()).func_body().unreachable();
            function.finish(Vec::new(), &mut harness.funcs)
        });
    for import in module
        .imports
        .iter()
        .filter(|import| import.module == "env")
    {
        let ImportKind::Function(function) = import.kind else {
            continue;
        };
        let ty = module.types.get(module.funcs.get(function).ty());
        let [params, results] = [ty.params(), ty.results()].map(|types| {
            types
                .iter()
                .map(|ty| match ty {
                    ValType::Ref(_) => ValType::Ref(RefType::EXTERNREF),
                    _ => *ty,
                })
                .collect::<Vec<_>>()
        });
        let locals = params.iter().map(|ty| harness.locals.add(*ty)).collect();
        let mut function = FunctionBuilder::new(&mut harness.types, &params, &results);
        let mut body = function.func_body();
        let kind = import.name.strip_prefix("__VERIFIER_nondet_");
        if kind.is_none()
            || !ty.params().is_empty()
            || !matches!(
                ty.results(),
                [ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64]
            )
        {
            body.call(unsupported).unreachable();
        } else {
            let local = harness.locals.add(ValType::I32);
            body.global_get(index)
                .local_tee(local)
                .i32_const(1)
                .binop(BinaryOp::I32Add)
                .global_set(index);
            let result = results[0];
            let width = if matches!(result, ValType::I64 | ValType::F64) {
                64
            } else {
                32
            };
            for (position, input) in inputs
                .iter()
                .enumerate()
                .filter(|(_, input)| Some(input.kind.as_str()) == kind)
            {
                let bits = extend_bits(input, width);
                let value = match result {
                    ValType::I32 => Value::I32(bits as i32),
                    ValType::I64 => Value::I64(bits as i64),
                    ValType::F32 => Value::F32(f32::from_bits(bits as u32)),
                    ValType::F64 => Value::F64(f64::from_bits(bits)),
                    _ => unreachable!(),
                };
                body.local_get(local)
                    .i32_const(position as i32)
                    .binop(BinaryOp::I32Eq)
                    .if_else(
                        None,
                        |then| {
                            then.const_(value).return_();
                        },
                        |_| {},
                    );
            }
            body.local_get(local)
                .i32_const(inputs.len() as i32)
                .binop(BinaryOp::I32LtU)
                .if_else(
                    None,
                    |then| {
                        then.call(mismatch).unreachable();
                    },
                    |_| {},
                )
                .call(exhausted)
                .unreachable();
        }
        let id = function.finish(locals, &mut harness.funcs);
        harness.exports.add(&import.name, id);
    }
    harness
}

fn has_shared_input_exhaustion_adapter(module: &Module) -> bool {
    module.funcs.by_name(SHARED_INPUT_EXHAUSTED).is_some()
        || module.exports.iter().any(|export| {
            export.name == SHARED_INPUT_EXHAUSTED && matches!(&export.item, ExportItem::Function(_))
        })
}

fn instrument_wasm(module: &mut Module, _: &SingleArgs) -> Result<Option<InstrumentationReport>> {
    instrument_module(module, &InstrumentationOptions::default()).map(Some)
}

fn classify(output: &str, property: PropertyKind) -> (String, String) {
    let trap = trap_line(output);
    if output.contains(MARK_EXHAUSTED) {
        return ("INPUT_INCOMPLETE".to_owned(), trap);
    }
    if output.contains(MARK_TYPE) {
        return ("DIVERGED_TYPE".to_owned(), trap);
    }
    if output.contains(MARK_UNSUPPORTED) {
        return ("UNSUPPORTED_IMPORT".to_owned(), trap);
    }
    let reached = REACH_FRAMES.iter().any(|frame| has_frame(output, frame))
        || output.contains("Assertion failed");
    if reached && (trap.contains("unreachable") || output.contains("Assertion failed")) {
        let result = if property == PropertyKind::Reachability {
            "CONFIRMED"
        } else {
            "REACHED_ASSERT"
        };
        return (result.to_owned(), trap);
    }
    if !trap.is_empty() {
        return ("DIVERGED_TRAP".to_owned(), trap);
    }
    ("NOT_REPRODUCED".to_owned(), String::new())
}

fn classify_memory(output: &str, expected: &BTreeSet<&str>) -> (String, String, String) {
    let (result, trap) = classify(output, PropertyKind::Memory);
    if matches!(
        result.as_str(),
        "INPUT_INCOMPLETE" | "DIVERGED_TYPE" | "UNSUPPORTED_IMPORT"
    ) {
        return (result, trap, String::new());
    }
    let class = if trap.contains("out of bounds memory access") {
        match first_trap_frame(output) {
            Some(frame) if frame.starts_with("__rz_") => {
                return (
                    "INSTRUMENTATION_ERROR".to_owned(),
                    trap,
                    format!("function={frame}"),
                );
            }
            Some(frame) if !frame.is_empty() && !frame.starts_with('<') => Some("oob"),
            _ => return (result, trap, "native_oob_origin=unknown".to_owned()),
        }
    } else {
        RZ_CLASSES
            .iter()
            .find(|class| has_frame(output, &format!("__rz_{class}")))
            .copied()
    };
    if let Some(class) = class {
        let detail = format!(
            "rz={class} expected={}",
            expected.iter().copied().collect::<Vec<_>>().join("|")
        );
        let result = if memory_class_matches(expected, class) {
            "CONFIRMED"
        } else {
            "CONFIRMED_OTHER_CLASS"
        };
        return (result.to_owned(), format!("__rz_{class}"), detail);
    }
    (result, trap, String::new())
}

fn trap_line(output: &str) -> String {
    ["wasm trap: ", "Error: "]
        .into_iter()
        .find_map(|prefix| output.lines().find_map(|line| line.split_once(prefix)))
        .map(|(_, value)| value.trim().to_owned())
        .unwrap_or_default()
}

fn first_trap_frame(output: &str) -> Option<&str> {
    output.lines().find_map(|line| {
        let (offset, function) = line
            .trim_start()
            .strip_prefix("0:")?
            .trim_start()
            .split_once(" - ")?;
        u64::from_str_radix(offset.trim().strip_prefix("0x")?, 16).ok()?;
        function.split_once('!').map(|(_, name)| name.trim())
    })
}

fn has_frame(output: &str, frame: &str) -> bool {
    let needle = format!("!{frame}");
    output.match_indices(&needle).any(|(index, _)| {
        output[index + needle.len()..]
            .chars()
            .next()
            .map(|c| !c.is_ascii_alphanumeric() && c != '_')
            .unwrap_or(true)
    })
}

fn append_detail(result: &mut ReplayResult, detail: &str) {
    if !result.detail.is_empty() {
        result.detail.push(' ');
    }
    result.detail.push_str(detail);
}

fn should_rerun_no_slice(result: &ReplayResult) -> bool {
    matches!(result.result.as_str(), "INPUT_INCOMPLETE" | "DIVERGED_TYPE")
}

fn no_slice_run(attempt: usize, result: &ReplayResult, stdin_hex: String) -> NoSliceRun {
    NoSliceRun {
        attempt,
        result: result.result.clone(),
        stdin_hex,
        exit_code: result.exit_code,
    }
}

fn stdin_hex_from(out_dir: &Path, name: &str) -> String {
    fs::read(out_dir.join(format!("{name}.stdin.bin")))
        .map(|bytes| hex_bytes(&bytes))
        .unwrap_or_default()
}

fn retain_initial_property(result: &mut ReplayResult, initial_property: &str) {
    if result.property != initial_property {
        let same_memory_property = initial_property.starts_with("memory: ")
            && result.property.starts_with("memory: ")
            && expected_mem_classes(initial_property).is_some_and(|expected| {
                result
                    .trap
                    .strip_prefix("__rz_")
                    .is_some_and(|actual| memory_class_matches(&expected, actual))
            });
        if result.result == "CONFIRMED" && same_memory_property {
            append_detail(result, "rerun_no_slice_same_memory_property=true");
            result.property = initial_property.to_owned();
            return;
        }
        if result.result == "CONFIRMED" {
            result.result = "NOT_REPRODUCED".to_owned();
        }
        append_detail(result, "rerun_no_slice_property_mismatch=true");
        result.property = initial_property.to_owned();
    }
}

fn clear_replay_artifacts(out_dir: &Path, name: &str) -> Result<()> {
    for suffix in [
        "env.wasm",
        "inputs.json",
        "stdin.bin",
        "rz.wasm",
        "rz.txt",
        "replay.txt",
    ] {
        let path = out_dir.join(format!("{name}.{suffix}"));
        match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.file_type().is_file() || metadata.file_type().is_symlink() => {
                fs::remove_file(&path).with_context(|| format!("remove {}", path.display()))?;
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).with_context(|| format!("inspect {}", path.display())),
        }
    }
    Ok(())
}

fn replay_case(
    job: &SingleArgs,
    out_dir: &Path,
    instrumentation: &MemoryInstrumentation<'_>,
    force_memory_instrumentation: bool,
) -> ReplayResult {
    let started = Instant::now();
    let mut result = replay_once(
        job,
        out_dir,
        &job.log,
        instrumentation,
        force_memory_instrumentation,
    );
    let initial_property = result.property.clone();
    let mut no_slice_runs = Vec::new();
    if should_rerun_no_slice(&result) {
        let attempt = 1;
        let failure = match rerun_esbmc_no_slice(
            &job.log,
            &out_dir.join(format!("{}.noslice.log", job.name)),
        ) {
            Ok(Some(log)) => match read_lossy(&log) {
                Ok(text) if solver_verdict(&text) == Some("VERIFICATION FAILED") => {
                    result = replay_once(
                        job,
                        out_dir,
                        &log,
                        instrumentation,
                        force_memory_instrumentation,
                    );
                    retain_initial_property(&mut result, &initial_property);
                    no_slice_runs.push(no_slice_run(
                        attempt,
                        &result,
                        stdin_hex_from(out_dir, &job.name),
                    ));
                    append_detail(&mut result, "rerun_no_slice=true");
                    None
                }
                Ok(_) => Some((
                    "NO_COUNTEREXAMPLE",
                    "--no-slice rerun did not yield a counterexample".to_owned(),
                )),
                Err(error) => Some(("ERROR", format!("read --no-slice log: {error}"))),
            },
            Ok(None) => Some(("NO_COMMAND", "log does not contain esbmc_cmd".to_owned())),
            Err(error) => Some(("ERROR", format!("ESBMC --no-slice rerun failed: {error:#}"))),
        };
        if let Some((status, detail)) = failure {
            no_slice_runs.push(NoSliceRun {
                attempt,
                result: status.to_owned(),
                stdin_hex: String::new(),
                exit_code: None,
            });
            append_detail(&mut result, &detail);
        }
    }
    result.no_slice_runs = no_slice_runs;
    result.seconds = rounded_seconds(started.elapsed());
    result
}

fn replay_once(
    job: &SingleArgs,
    out_dir: &Path,
    log_path: &Path,
    instrumentation: &MemoryInstrumentation<'_>,
    force_memory_instrumentation: bool,
) -> ReplayResult {
    let mut result = ReplayResult::new(&job.name);
    let mut operation = || -> Result<()> {
        clear_replay_artifacts(out_dir, &job.name)?;
        let log = read_lossy(log_path)?;
        let counterexample = has_counterexample(&log);
        let log = latest_solver_run(&log);
        let (property_kind, property_text) = parse_property(log);
        result.property = if property_text.is_empty() {
            property_kind.as_str().to_owned()
        } else {
            format!("{}: {property_text}", property_kind.as_str())
        };
        if property_kind == PropertyKind::None || !counterexample {
            result.result = "NO_COUNTEREXAMPLE".to_owned();
            return Ok(());
        }
        if property_kind == PropertyKind::ModelLimit {
            result.result = "MODEL_LIMIT".to_owned();
            return Ok(());
        }
        let expected = expected_mem_classes(&property_text).unwrap_or_default();
        let inputs = parse_inputs(log);
        result.inputs = inputs.len();
        let stdin_bytes = inputs_to_stdin(&inputs)?;
        fs::create_dir_all(out_dir).with_context(|| format!("create {}", out_dir.display()))?;
        let bytes = fs::read(&job.wasm).with_context(|| format!("read {}", job.wasm.display()))?;
        let mut module =
            Module::from_buffer(&bytes).with_context(|| format!("parse {}", job.wasm.display()))?;
        let shared_input_exhaustion_adapter = has_shared_input_exhaustion_adapter(&module);
        let harness = out_dir.join(format!("{}.env.wasm", job.name));
        fs::write(&harness, build_harness(&module, &inputs).emit_wasm())
            .with_context(|| format!("write {}", harness.display()))?;
        fs::write(
            out_dir.join(format!("{}.inputs.json", job.name)),
            serde_json::to_string_pretty(&inputs)?,
        )?;
        fs::write(
            out_dir.join(format!("{}.stdin.bin", job.name)),
            &stdin_bytes,
        )?;
        let mut target = job.wasm.clone();
        let mut arguments = vec![
            OsString::from("run"),
            OsString::from("--preload"),
            OsString::from(format!("env={}", harness.display())),
        ];
        let report = if property_kind == PropertyKind::Memory || force_memory_instrumentation {
            instrumentation(&mut module, job).context("memory instrumentation failed")?
        } else {
            None
        };
        let memory_mode = report.is_some();
        if let Some(report) = report {
            target = out_dir.join(format!("{}.rz.wasm", job.name));
            fs::write(&target, module.emit_wasm())
                .with_context(|| format!("failed to write {}", target.display()))
                .context("memory instrumentation failed")?;
            fs::write(
                out_dir.join(format!("{}.rz.txt", job.name)),
                report.messages.join("\n"),
            )?;
            arguments.extend([
                OsString::from("--wasm-features"),
                OsString::from("multi-memory"),
            ]);
        }
        arguments.push(target.as_os_str().to_owned());
        let captured = run_process(
            OsString::from("wasmtime"),
            arguments.clone(),
            Some(&stdin_bytes),
        )?;
        let status = captured
            .exit_status
            .code()
            .map(|code| code as i32)
            .unwrap_or(-1);
        let mut combined = String::from_utf8_lossy(&captured.stderr).into_owned();
        combined.push_str(&String::from_utf8_lossy(&captured.stdout));
        let replay_log = out_dir.join(format!("{}.replay.txt", job.name));
        fs::write(
            &replay_log,
            format!("{}\n\n{combined}", display_command("wasmtime", &arguments)?),
        )?;
        result.exit_code = Some(status);
        if combined.contains("wasm trap: interrupt") {
            result.result = "TIMEOUT".to_owned();
            result.trap = "interrupt (wasm-timeout)".to_owned();
        } else if shared_input_exhaustion_adapter
            && (status == SHARED_INPUT_EXHAUSTED_EXIT
                || has_frame(&combined, SHARED_INPUT_EXHAUSTED))
        {
            result.result = "INPUT_INCOMPLETE".to_owned();
            result.trap = "shared stdin input exhausted".to_owned();
        } else if memory_mode {
            (result.result, result.trap, result.detail) = classify_memory(&combined, &expected);
        } else {
            (result.result, result.trap) = classify(&combined, property_kind);
            if matches!(property_kind, PropertyKind::Other | PropertyKind::Memory)
                && !matches!(
                    result.result.as_str(),
                    "INPUT_INCOMPLETE" | "DIVERGED_TYPE" | "UNSUPPORTED_IMPORT"
                )
            {
                result.detail = result.result.clone();
                result.result = "SKIPPED_PROPERTY".to_owned();
            }
        }
        result.artifacts = replay_log.display().to_string();
        Ok(())
    };
    if let Err(error) = operation() {
        result.result = "ERROR".to_owned();
        result.detail = format!("{error:#}");
    }
    result
}

fn latest_solver_run(log: &str) -> &str {
    log.rsplit("\n[wbmc] esbmc_begin ").next().unwrap_or(log)
}

fn solver_command_text(line: &str) -> Option<&str> {
    line.strip_prefix("[wbmc] esbmc_cmd: ")
        .or_else(|| line.strip_prefix("[run.py] esbmc_cmd: "))
}

fn solver_verdict(log: &str) -> Option<&str> {
    let mut verdict = None;
    for line in latest_solver_run(log).lines().map(str::trim_start) {
        match line.trim() {
            "VERIFICATION FAILED" | "VERIFICATION SUCCESSFUL" | "VERIFICATION UNKNOWN" => {
                verdict = Some(line.trim());
            }
            "Violated property:" | "** Results:" | "[Counterexample]" => verdict = None,
            _ if solver_command_text(line).is_some() => verdict = None,
            _ => {}
        }
    }
    verdict
}

fn has_counterexample(log: &str) -> bool {
    match solver_verdict(log) {
        Some("VERIFICATION FAILED") => true,
        Some(_) => false,
        None => {
            let mut properties = 0;
            for line in log.lines().map(str::trim_start) {
                if line.trim() == "Violated property:" {
                    properties += 1;
                } else if line.starts_with("VERIFICATION ")
                    || line.trim() == "** Results:"
                    || solver_command_text(line).is_some()
                    || line.starts_with("[wbmc] esbmc_begin ")
                {
                    return false;
                }
            }
            properties == 1
        }
    }
}

fn esbmc_command_from_log(log: &str) -> Result<Option<Vec<String>>> {
    let Some(command) = latest_solver_run(log)
        .lines()
        .rev()
        .find_map(solver_command_text)
    else {
        return Ok(None);
    };
    let arguments = shell_split(command)?;
    if arguments.len() < 2 || arguments[0].is_empty() || arguments[1].is_empty() {
        bail!("malformed esbmc_cmd in log");
    }
    Ok(Some(arguments))
}

fn rerun_esbmc_no_slice(source_log: &Path, destination: &Path) -> Result<Option<PathBuf>> {
    let log = read_lossy(source_log)?;
    let Some(mut argv) = esbmc_command_from_log(&log)? else {
        return Ok(None);
    };
    anyhow::ensure!(
        Path::new(&argv[1]).is_file(),
        "generated C from esbmc_cmd not found or not a file: {}",
        argv[1]
    );
    if !argv.iter().any(|arg| arg == "--no-slice") {
        argv.push("--no-slice".to_owned());
    }
    let program = argv.remove(0);
    let args: Vec<OsString> = argv.iter().map(OsString::from).collect();
    let captured = run_process(OsString::from(&program), args, None)?;
    let mut output = String::from_utf8_lossy(&captured.stdout).into_owned();
    output.push_str(&String::from_utf8_lossy(&captured.stderr));
    let mut rendered = vec![program];
    rendered.extend(argv);
    fs::write(
        destination,
        format!(
            "[counterexample-replay] {}\n{output}",
            shell_join(&rendered)?
        ),
    )
    .with_context(|| format!("write {}", destination.display()))?;
    Ok(Some(destination.to_path_buf()))
}

fn optional_bytes(path: &Path) -> Result<Option<Vec<u8>>> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
    }
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(text, "{byte:02x}").expect("write hex bytes to string");
    }
    text
}

fn replay_record<'a>(
    result: &'a ReplayResult,
    scratch: &Path,
    out_dir: &Path,
    name: &str,
) -> Result<ReplayRecord<'a>> {
    let input_values = optional_bytes(&scratch.join(format!("{name}.inputs.json")))?
        .map(|bytes| serde_json::from_slice(&bytes))
        .transpose()
        .context("parse recovered inputs")?
        .unwrap_or_default();
    let stdin_hex =
        hex_bytes(&optional_bytes(&scratch.join(format!("{name}.stdin.bin")))?.unwrap_or_default());
    let execution_log = optional_bytes(&scratch.join(format!("{name}.replay.txt")))?
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
        .unwrap_or_default();
    let instrumentation = optional_bytes(&scratch.join(format!("{name}.rz.txt")))?
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
        .unwrap_or_default();
    let mut noslice_logs = Vec::new();
    if !result.no_slice_runs.is_empty() {
        let filename = format!("{name}.noslice.log");
        let source = scratch.join(&filename);
        if source.is_file() {
            let destination = out_dir.join(filename);
            fs::copy(&source, &destination)
                .with_context(|| format!("save {}", destination.display()))?;
            noslice_logs.push(destination.display().to_string());
        }
    }
    Ok(ReplayRecord {
        result,
        input_values,
        stdin_hex,
        execution_log,
        instrumentation,
        noslice_logs,
    })
}

fn cmd_single(mut args: SingleArgs, instrumentation: &MemoryInstrumentation<'_>) -> Result<i32> {
    args.name = file_stem(&args.wasm)?;
    let out_dir = temporary_directory()?;
    let record_path = out_dir.join(format!("{}.replay.json", args.name));
    println!("artifacts={}", record_path.display());
    std::io::stdout().flush()?;
    let scratch = tempfile::Builder::new()
        .prefix(".replay-work-")
        .tempdir_in(&out_dir)?;
    let result = replay_case(&args, scratch.path(), instrumentation, false);
    let record = replay_record(&result, scratch.path(), &out_dir, &args.name)?;
    let rendered = result_json(&record);
    fs::write(&record_path, &rendered)
        .with_context(|| format!("write {}", record_path.display()))?;
    println!("result={}", result.result);
    Ok(if result.result == "CONFIRMED" { 0 } else { 1 })
}

fn run_process(
    program: OsString,
    args: Vec<OsString>,
    stdin_data: Option<&[u8]>,
) -> Result<CapturedOutput> {
    let mut command = Exec::cmd(&program)
        .args(&args)
        .stdin(Redirection::Null)
        .stdout(Redirection::Pipe)
        .stderr(Redirection::Pipe);
    if let Some(data) = stdin_data {
        command = command.stdin(data.to_vec());
    }
    let mut child = command
        .start()
        .with_context(|| format!("start {}", Path::new(&program).display()))?;
    let mut communicator = child.communicate().inspect_err(|_| {
        let _ = child.kill();
        let _ = child.wait();
    })?;
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let _ = communicator.read_to(&mut stdout, &mut stderr);
    drop(communicator);
    let waited = child.wait();
    if waited.is_err() {
        let _ = child.kill();
    }
    let status = child.wait();
    waited.context("wait for child process")?;
    Ok(CapturedOutput {
        exit_status: status.context("reap child process")?,
        stdout,
        stderr,
    })
}

fn shell_split(text: &str) -> Result<Vec<String>> {
    shlex::split(text).ok_or_else(|| anyhow!("invalid shell syntax in command line"))
}

fn shell_join(arguments: &[String]) -> Result<String> {
    shlex::try_join(arguments.iter().map(String::as_str)).context("shell-quote command arguments")
}

fn display_command(program: &str, arguments: &[OsString]) -> Result<String> {
    let words: Vec<_> = arguments.iter().map(|s| s.to_string_lossy()).collect();
    shlex::try_join(std::iter::once(program).chain(words.iter().map(|s| s.as_ref())))
        .context("shell-quote command arguments")
}

fn serialize_seconds<S: Serializer>(seconds: &f64, serializer: S) -> Result<S::Ok, S::Error> {
    let rounded: f64 = format!("{seconds:.2}")
        .parse()
        .expect("parse rounded replay duration");
    serializer.serialize_f64(rounded)
}

fn result_json(result: &impl Serialize) -> String {
    serde_json::to_string_pretty(result).expect("serialize replay result")
}

fn rounded_seconds(duration: Duration) -> f64 {
    (duration.as_secs_f64() * 100.0).round() / 100.0
}

fn file_stem(path: &Path) -> Result<String> {
    path.file_stem()
        .and_then(OsStr::to_str)
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("path has no UTF-8 file stem: {}", path.display()))
}

fn read_lossy(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn temporary_directory() -> Result<PathBuf> {
    temporary_directory_in(&Path::new(env!("CARGO_MANIFEST_DIR")).join("output"))
}

fn temporary_directory_in(root: &Path) -> Result<PathBuf> {
    fs::create_dir_all(root).with_context(|| format!("create {}", root.display()))?;
    Ok(tempfile::Builder::new()
        .prefix("counterexample_replay_")
        .tempdir_in(root)?
        .keep())
}
