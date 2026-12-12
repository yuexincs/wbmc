mod c_model_generation;
mod dataflow_simplification;
mod ir;
mod linear_memory_access_rewriting;
mod region_provenance_analysis;
mod scalar_promotion;
mod wasm_translation;
use crate::ir::OptLevel;
use crate::wasm_translation::translate_module;
use anyhow::{bail, Context, Result};
use clap::Parser;
use regex::Regex;
use serde::Serialize;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "wbmc", about = "WebAssembly bounded model checking with ESBMC")]
struct Cli {
    #[arg(value_name = "WASM")]
    input: PathBuf,
    #[arg(
        long,
        value_enum,
        default_value_t = OptLevel::Scalar,
        help = "Cumulative opts: base < dataflow < region < scalar (default)"
    )]
    opt: OptLevel,
    #[arg(long, default_value = "unreach-call", value_parser = ["unreach-call", "memsafety", "memcleanup"])]
    property: String,
    #[arg(long)]
    force_realloc_success: bool,
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    unwind: Option<u32>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    std::process::exit(run(&cli)?);
}

fn compile_wasm(
    bytes: &[u8],
    opt: OptLevel,
    check_memcleanup: bool,
    evaluate_prefix: bool,
    bounds: &[u32],
    suggest_unwind: bool,
    report: &dyn Fn(&str) -> Result<()>,
) -> Result<(String, Vec<slots::Slots>, Option<u32>)> {
    if check_memcleanup && !opt.region() {
        bail!("memory cleanup instrumentation requires --opt region or --opt scalar");
    }
    let mut cmod = translate_module(bytes, report)?;
    if opt.region() && cmod.stack_pointer.is_none() {
        bail!("--opt region or scalar requires a __stack_pointer global");
    }
    dataflow_simplification::run(&mut cmod, opt)?;
    let layout = region_provenance_analysis::run(&mut cmod, opt)?;
    if let Some(outcome) = scalar_promotion::run(&mut cmod, opt, evaluate_prefix) {
        report(&format!("[static-prefix] {outcome}"))?;
    }
    let preferred = suggest_unwind
        .then(|| unwind::preferred_bound(&cmod))
        .flatten();
    let mut bounds = bounds.to_vec();
    if let Some(bound) = preferred.filter(|bound| !bounds.contains(bound)) {
        bounds.push(bound);
    }
    let (text, estimates) =
        c_model_generation::run(&mut cmod, opt, layout.as_ref(), check_memcleanup, &bounds)?;
    Ok((text, estimates, preferred))
}

#[derive(Serialize)]
struct CaseResult {
    pub result: String,
    pub seconds: u64,
    pub log_path: String,
    pub region_slots: u64,
    pub heap_slots: u64,
    pub unwind: u32,
}

impl CaseResult {
    fn new(result: &str, start: Instant) -> Self {
        Self {
            result: result.into(),
            seconds: start.elapsed().as_secs(),
            log_path: "-".into(),
            region_slots: 3,
            heap_slots: 3,
            unwind: 0,
        }
    }
}

fn run(options: &Cli) -> Result<i32> {
    let input = &options.input;
    let start = Instant::now();
    let directory = fs::canonicalize(output_dir(input)?)?;
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    let log = directory.join(format!("{stem}.log"));
    File::create(&log).with_context(|| format!("create {}", log.display()))?;
    println!("log={}", log.display());
    std::io::stdout().flush()?;
    let result = match run_case(options, &log, start) {
        Ok(result) => result,
        Err(error) => {
            append(&log, &format!("\n[wbmc] error: {error:#}\n"))?;
            CaseResult::new("ERROR", start)
        }
    };
    finish_result(&log, result)
}

fn finish_result(log: &Path, mut result: CaseResult) -> Result<i32> {
    result.log_path = log.to_string_lossy().into_owned();
    append(
        log,
        &format!("\n[wbmc-result] {}\n", serde_json::to_string(&result)?),
    )?;
    println!("result={}", result.result);
    Ok(i32::from(!matches!(
        result.result.as_str(),
        "SUCCESSFUL" | "FAILED" | "FAILED_MEM" | "FAILED_CLEANUP"
    )))
}

fn translate_logged<T>(
    log: &Path,
    translate: impl FnOnce(&dyn Fn(&str) -> Result<()>) -> Result<T>,
) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        translate(&|message| append(log, &format!("{message}\n")))
    }))
    .unwrap_or_else(|panic| {
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("unknown panic");
        Err(anyhow::anyhow!("translation panic: {message}"))
    })
}

fn output_dir(input: &Path) -> Result<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("output");
    fs::create_dir_all(&root)?;
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    Ok(tempfile::Builder::new()
        .prefix(&format!("wbmc_{stem}_"))
        .tempdir_in(root)?
        .keep())
}

fn run_case(options: &Cli, log: &Path, start: Instant) -> Result<CaseResult> {
    let reach_disable_checks = options.property == "unreach-call" && options.opt.region();
    if reach_disable_checks {
        append(log, "[wbmc] reach_disable_checks=true\n")?;
    }
    let input = &options.input;
    if !input.is_file() {
        append(
            log,
            &format!("error: Wasm file not found: {}\n", input.display()),
        )?;
        return Ok(CaseResult::new("MISSING_WASM", start));
    }
    let input = fs::canonicalize(input)?;
    let c_path = log.with_extension("c");
    let bounds: Vec<u32> = options.unwind.map_or_else(
        || (0..=20).map(|shift| 1 << shift).collect(),
        |bound| vec![bound],
    );
    let (mut estimates, preferred) = match translate_logged(log, |report| {
        let bytes = fs::read(&input).with_context(|| format!("reading {}", input.display()))?;
        let (mut text, estimates, preferred) = compile_wasm(
            &bytes,
            options.opt,
            options.property == "memcleanup" && options.opt.region(),
            true,
            &bounds,
            options.unwind.is_none() && options.property == "unreach-call",
            report,
        )?;
        if reach_disable_checks {
            text.insert_str(0, "#define WBMC_REACH_DISABLE_CHECKS 1\n");
        }
        if options.property == "memsafety" {
            text.insert_str(0, "#define WBMC_CHECK_MEMSAFETY\n");
        }
        fs::write(&c_path, text).with_context(|| format!("writing {}", c_path.display()))?;
        Ok((estimates, preferred))
    }) {
        Ok(estimates) => estimates,
        Err(error) => {
            append(
                log,
                &format!("\n[wbmc] stop reason=error stage=translation error={error:#}\n"),
            )?;
            return Ok(CaseResult::new("WBMC_ERROR", start));
        }
    };
    let c_path = fs::canonicalize(c_path)?;
    let executable = which::which("esbmc")
        .context("resolve ESBMC executable from PATH")?
        .canonicalize()
        .context("resolve ESBMC executable path")?;
    let doubling = options.unwind.is_none();
    if let Some(bound) = preferred {
        estimates.sort_by_key(|slots| (slots.unwind != bound, slots.unwind));
        append(
            log,
            &format!("[wbmc] unwind_hint={bound} source=loop_counter\n"),
        )?;
    }
    let mut result = CaseResult::new("UNKNOWN", start);
    for slots in &estimates {
        let bound = slots.unwind;
        result.unwind = bound;
        result.region_slots = slots.region_slots;
        result.heap_slots = slots.heap_slots;
        if let Some(error) = slots.error.as_deref() {
            result.result = "ERROR".into();
            append(
                log,
                &format!("\n[wbmc] stop reason=slot_error unwind={bound} error={error:?}\n"),
            )?;
            break;
        }
        let attempt = Instant::now();
        let timeout = preferred.map(|hint| if bound < hint { 30 } else { 600 });
        let (status, reason, text) = solve(&executable, &c_path, log, slots, options, timeout)?;
        result.result = status.into();
        let truncated = status == "SUCCESSFUL" && unwind_incomplete(&text);
        let retry =
            reason == Some("attempt_timeout") || (status == "ERROR" && preferred == Some(bound));
        let seconds = attempt.elapsed().as_secs();
        let reason = reason
            .map(|reason| format!(" reason={reason}"))
            .unwrap_or_default();
        append(
            log,
            &format!(
                "\n[wbmc] esbmc_end unwind={bound} result={status}{reason} seconds={seconds} truncated={truncated}\n",
            ),
        )?;
        if retry {
            continue;
        }
        if !doubling || !truncated {
            break;
        }
        if bound == 1 << 20 {
            result.result = "UNKNOWN".into();
            append(
                log,
                &format!("\n[wbmc] stop reason=unwind_cap unwind={bound}\n"),
            )?;
        }
    }
    result.seconds = start.elapsed().as_secs();
    Ok(result)
}

fn solve(
    executable: &Path,
    c_path: &Path,
    log: &Path,
    slots: &slots::Slots,
    options: &Cli,
    timeout: Option<u32>,
) -> Result<(&'static str, Option<&'static str>, String)> {
    let mut args = vec![executable.as_os_str().into(), c_path.as_os_str().into()];
    if slots.region_slots != 3 {
        args.push(format!("-DWBMC_STACK_SLOTS={}", slots.region_slots).into());
    }
    if slots.heap_slots != 3 {
        args.push(format!("-DWBMC_HEAP_SLOTS={}", slots.heap_slots).into());
    }
    if options.force_realloc_success {
        args.push("-DWBMC_FORCE_REALLOC_SUCCESS=1".into());
    }
    args.extend(
        [
            "--force-malloc-success",
            "--no-unwinding-assertion",
            "--enable-keep-alive",
            "--z3",
            "--32",
            "--no-align-check",
            "--no-div-by-zero-check",
            "--no-vla-size-check",
            "--no-library-assertions",
        ]
        .map(OsString::from),
    );
    if matches!(options.property.as_str(), "unreach-call" | "memcleanup") {
        args.extend(["--no-bounds-check", "--no-pointer-check"].map(OsString::from));
    }
    args.extend([OsString::from("--unwind"), slots.unwind.to_string().into()]);
    if let Some(seconds) = timeout {
        args.extend([OsString::from("--timeout"), seconds.to_string().into()]);
    }
    let words: Vec<_> = args.iter().map(|s| s.to_string_lossy()).collect();
    let shell = shlex::try_join(words.iter().map(|s| s.as_ref()))?;
    if let Ok(stdbuf) = which::which("stdbuf") {
        args.splice(0..0, [stdbuf.into_os_string(), "-oL".into(), "-eL".into()]);
    }
    append(log, &format!(
        "\n[wbmc] esbmc_begin unwind={} stack_slots={} heap_slots={} strategy={}\n[wbmc] esbmc_cmd: {shell}\n",
        slots.unwind, slots.region_slots, slots.heap_slots,
        if timeout.is_some() { "counter" } else if options.unwind.is_none() { "doubling" } else { "override" },
    ))?;
    let offset = fs::metadata(log)?.len();
    let code = execute(&args, log)?;
    let text = read_lossy(log, offset)?;
    if code != 0 && text.contains("Timed out") {
        return Ok(("UNKNOWN", Some("attempt_timeout"), text));
    }
    if code != 0 && !matches(&text, r"VERIFICATION (SUCCESSFUL|FAILED)") {
        append(log, &format!("\n[wbmc] esbmc_exit code={code}\n"))?;
    }
    let memory = matches!(options.property.as_str(), "memsafety" | "memcleanup");
    let (status, reason) = classify(&text, code, memory);
    Ok((status, reason, text))
}

fn execute(args: &[OsString], output: &Path) -> Result<i32> {
    let mut command = Command::new(&args[0]);
    command.args(&args[1..]);
    let file = OpenOptions::new().create(true).append(true).open(output)?;
    command
        .stdout(Stdio::from(file.try_clone()?))
        .stderr(Stdio::from(file));
    let status = command.status().context("run ESBMC command")?;
    Ok(status
        .code()
        .unwrap_or_else(|| -status.signal().unwrap_or(1)))
}

fn append(path: &Path, text: &str) -> Result<()> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?
        .write_all(text.as_bytes())?;
    Ok(())
}

fn read_lossy(path: &Path, offset: u64) -> Result<String> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn matches(text: &str, pattern: &str) -> bool {
    Regex::new(pattern)
        .expect("constant result pattern")
        .is_match(text)
}

fn violated_property(text: &str) -> &str {
    let headers =
        Regex::new(r"(?m)^Violated property:[ \t]*\r?$").expect("constant property pattern");
    let Some(header) = headers.find_iter(text).last() else {
        return "";
    };
    let block = text[header.end()..].strip_prefix('\n').unwrap_or("");
    let mut length = 0;
    for line in block.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed == "** Results:" || trimmed.starts_with("VERIFICATION ") {
            break;
        }
        length += line.len();
    }
    &block[..length]
}

fn classify(text: &str, code: i32, memory: bool) -> (&'static str, Option<&'static str>) {
    if text.contains("PARSING ERROR") || text.contains("Segmentation fault") {
        return ("ERROR", None);
    }
    let mut verdict = None;
    for line in text.lines().map(str::trim) {
        match line {
            "VERIFICATION SUCCESSFUL" | "VERIFICATION FAILED" | "VERIFICATION UNKNOWN" => {
                verdict = Some(line);
            }
            "Violated property:" | "** Results:" => verdict = None,
            _ => {}
        }
    }
    match verdict {
        Some("VERIFICATION SUCCESSFUL") => return ("SUCCESSFUL", None),
        Some("VERIFICATION UNKNOWN") => return ("UNKNOWN", None),
        Some("VERIFICATION FAILED") => {}
        _ => return (if code != 0 { "ERROR" } else { "UNKNOWN" }, None),
    }
    let last = violated_property(text);
    if last.contains("WBMC_LINEAR_MEMORY_FALLBACK") {
        return ("UNKNOWN", Some("WBMC_LINEAR_MEMORY_FALLBACK"));
    }
    if matches(
        last,
        r"\b(?:stack_size|heap_size)\s*<|\bfunction\s+wbmc_add_(?:stack|heap)\b",
    ) {
        return ("FAILED_SLOTS", None);
    }
    if !memory {
        return ("FAILED", None);
    }
    if matches(
        last,
        r"(?i)\bmemory not cleaned up\b|\bfunction\s+wbmc_check_memcleanup\b",
    ) {
        return ("FAILED_CLEANUP", None);
    }
    if matches(
        last,
        r"(?i)out of bounds|array bounds|dereference failure|invalid pointer|buffer overflow|accessing array|pointer arithmetic|invalid dereference|invalid realloc|memory leak|double free|null or low-address dereference|use after free|(?:heap|stack) overflow|free must have zero pointer offset|valid-deref|VLA array dimension",
    ) {
        return ("FAILED_MEM", None);
    }
    if matches(
        last,
        r"(?i)\bfunction\s+reach_error\b|\b(?:wbmc_)?(?:__assert_fail|__VERIFIER_assert)\b|\bwbmc_reach_error\b|assertion 0",
    ) {
        return ("FAILED_ASSERT", None);
    }
    ("FAILED_OTHER", None)
}

fn unwind_incomplete(text: &str) -> bool {
    if matches(
        text,
        r"(?m)^Not unwinding loop \d+ iteration \d+\s+file (\S+)",
    ) {
        return true;
    }
    Regex::new(r"(?m)^Unwinding recursion \S+ iteration (\d+) \((\d+) max\)")
        .expect("constant recursion pattern")
        .captures_iter(text)
        .any(|capture| {
            let current = capture[1].parse::<u64>();
            let maximum = capture[2].parse::<u64>();
            matches!((current, maximum), (Ok(current), Ok(maximum)) if current >= maximum)
        })
}

mod unwind {
    use crate::dataflow_simplification::{cyclic_blocks, ScalarSsa};
    use crate::ir::{CExpr, CModule, CStmt};
    use std::collections::{BTreeMap, BTreeSet};

    type Definitions<'a> = BTreeMap<&'a str, Option<&'a CExpr>>;

    fn follow<'a>(mut expr: &'a CExpr, definitions: &Definitions<'a>) -> &'a CExpr {
        for _ in 0..32 {
            match expr {
                CExpr::Cast { e, .. } => expr = e,
                CExpr::Sym(name) => match definitions.get(name.as_str()) {
                    Some(Some(value)) => expr = value,
                    _ => break,
                },
                _ => break,
            }
        }
        expr
    }

    fn increments(value: &CExpr, counter: &CExpr, definitions: &Definitions<'_>) -> bool {
        match follow(value, definitions) {
            CExpr::Binary { op: "+", l, r } => {
                (follow(l, definitions) == counter
                    && follow(r, definitions).as_int().map(|v| v.0) == Some(1))
                    || (follow(r, definitions) == counter
                        && follow(l, definitions).as_int().map(|v| v.0) == Some(1))
            }
            _ => false,
        }
    }

    fn counter_updated(
        counter: &CExpr,
        ssa: &ScalarSsa,
        cycle: &BTreeSet<usize>,
        definitions: &Definitions<'_>,
    ) -> bool {
        cycle.iter().any(|&id| {
            let block = &ssa.blocks[id];
            block.statements.iter().any(|stmt| match stmt {
                CStmt::Assign { lhs, rhs } => {
                    lhs == counter && increments(rhs, counter, definitions)
                }
                _ => false,
            }) || block.phis.iter().any(|phi| {
                counter.as_sym() == Some(phi.dest.as_str())
                    && phi.incoming.iter().any(|(predecessor, name)| {
                        cycle.contains(predecessor)
                            && definitions
                                .get(name.as_str())
                                .and_then(|v| *v)
                                .is_some_and(|value| increments(value, counter, definitions))
                    })
            })
        })
    }

    fn inspect(
        expr: &CExpr,
        ssa: &ScalarSsa,
        cycle: &BTreeSet<usize>,
        definitions: &Definitions<'_>,
        depth: u32,
        result: &mut Vec<u32>,
    ) {
        if depth == 0 {
            return;
        }
        let expr = follow(expr, definitions);
        if let CExpr::Binary {
            op: "<" | "<=" | ">" | ">=" | "!=",
            l,
            r,
        } = expr
        {
            for (counter, limit) in [(l, r), (r, l)] {
                let counter = follow(counter, definitions);
                if let Some((limit, _)) = follow(limit, definitions).as_int() {
                    if (1..(1 << 20)).contains(&limit)
                        && counter_updated(counter, ssa, cycle, definitions)
                    {
                        result.push(limit as u32 + 1);
                    }
                }
            }
        }
        expr.for_each_child(&mut |child| {
            inspect(child, ssa, cycle, definitions, depth - 1, result)
        });
    }

    pub(crate) fn preferred_bound(module: &CModule) -> Option<u32> {
        let mut candidates = Vec::new();
        for function in &module.functions {
            let ssa = &function.ssa;
            let Ok(graph) = ssa.control_flow_graph(|block| block.terminator.successors()) else {
                continue;
            };
            let cycle = cyclic_blocks(&graph);
            let mut definitions = Definitions::new();
            for &id in &ssa.reachable {
                for stmt in &ssa.blocks[id].statements {
                    if let Some((name, value)) = stmt.as_scalar_assignment() {
                        definitions
                            .entry(name)
                            .and_modify(|v| *v = None)
                            .or_insert(Some(value));
                    }
                }
            }
            for &id in &cycle {
                if let Some(condition) = ssa.blocks[id].terminator.expr() {
                    inspect(condition, ssa, &cycle, &definitions, 16, &mut candidates);
                }
            }
        }
        candidates.into_iter().max()
    }
}

pub(crate) mod slots {
    use crate::dataflow_simplification::{cyclic_blocks, dfs_backedges, ScalarSsa};
    use crate::ir::{CExpr, CModule, LifecycleEvent, MemoryVisitor, ADD_STACK, W_CALLOC, W_MALLOC};
    use anyhow::{Context, Result};
    use petgraph::algo::kosaraju_scc;
    use petgraph::graphmap::DiGraphMap;
    use petgraph::visit::{Dfs, Reversed, VisitMap, Walker};
    use std::collections::BTreeMap;

    #[derive(Clone, Debug)]
    pub(crate) struct Slots {
        pub unwind: u32,
        pub region_slots: u64,
        pub heap_slots: u64,
        pub error: Option<String>,
    }

    #[derive(Default)]
    struct FunctionFacts {
        stack: bool,
        allocations: Vec<u32>,
        calls: Vec<(usize, u32)>,
    }

    struct Collect<'a> {
        defined: &'a BTreeMap<&'a str, usize>,
        facts: &'a mut FunctionFacts,
        depth: u32,
    }

    impl MemoryVisitor for Collect<'_> {
        type ReadResult = ();

        fn access(&mut self, _expr: &CExpr, _stored_value: Option<&CExpr>) {}

        fn call(&mut self, callee: &str) {
            self.facts.stack |= callee == ADD_STACK;
            if matches!(callee, W_MALLOC | W_CALLOC) {
                self.facts.allocations.push(self.depth);
            }
            if let Some(&target) = self.defined.get(callee) {
                self.facts.calls.push((target, self.depth));
            }
        }

        fn lifecycle(&mut self, event: &LifecycleEvent) {
            self.call(event.runtime_callee());
        }
    }

    fn loop_depths(ssa: &ScalarSsa) -> Result<BTreeMap<usize, u32>> {
        let graph = ssa.control_flow_graph(|block| block.terminator.successors())?;
        let mut depth: BTreeMap<_, _> = ssa.reachable.iter().map(|&id| (id, 0u32)).collect();
        for (tail, header) in dfs_backedges(&graph, ssa.entry) {
            let mut walk = Dfs::new(Reversed(&graph), tail);
            walk.discovered.visit(header);
            for node in std::iter::once(header).chain(walk.iter(Reversed(&graph))) {
                let count = depth.get_mut(&node).unwrap();
                *count = count.checked_add(1).context("loop depth exceeds u32")?;
            }
        }
        for node in cyclic_blocks(&graph) {
            let count = depth.get_mut(&node).unwrap();
            *count = (*count).max(1);
        }
        Ok(depth)
    }

    fn module_facts(cmod: &CModule, cleanup: bool) -> Result<Vec<FunctionFacts>> {
        let defined: BTreeMap<_, _> = cmod
            .functions
            .iter()
            .enumerate()
            .map(|(id, function)| (function.name.as_str(), id))
            .chain(std::iter::once(("main", cmod.functions.len())))
            .collect();
        let mut facts = Vec::with_capacity(defined.len());
        for function in &cmod.functions {
            let mut function_facts = FunctionFacts::default();
            if !cleanup || function.name != "wbmc_abort" {
                let depths = loop_depths(&function.ssa)?;
                let mut collect = Collect {
                    defined: &defined,
                    facts: &mut function_facts,
                    depth: 0,
                };
                for &id in &function.ssa.reachable {
                    let block = &function.ssa.blocks[id];
                    collect.depth = depths[&id];
                    for stmt in &block.statements {
                        collect.statement(stmt);
                    }
                    collect.terminator(&block.terminator);
                }
            }
            facts.push(function_facts);
        }
        let mut main = FunctionFacts::default();
        let mut collect = Collect {
            defined: &defined,
            facts: &mut main,
            depth: 0,
        };
        collect.call(&cmod.entry);
        facts.push(main);
        Ok(facts)
    }

    fn scaled(value: u64, unwind: u64, depth: u32) -> Result<u64> {
        if value == 0 {
            return Ok(0);
        }
        unwind
            .checked_pow(depth)
            .and_then(|factor| value.checked_mul(factor))
            .context("slot estimate exceeds u64")
    }

    fn estimate_bound(
        facts: &[FunctionFacts],
        graph: &DiGraphMap<usize, ()>,
        components: &[Vec<usize>],
        unwind: u32,
    ) -> Result<Slots> {
        let bound = u64::from(unwind.max(1));
        let mut component_of = vec![0; facts.len()];
        for (id, members) in components.iter().enumerate() {
            for &member in members {
                component_of[member] = id;
            }
        }
        let mut chains = vec![0u64; components.len()];
        let mut allocations = vec![0u64; components.len()];
        let mut incoming = vec![false; components.len()];
        let mut recursive_stack = false;
        for (id, members) in components.iter().enumerate() {
            let cyclic = members.len() > 1 || graph.contains_edge(members[0], members[0]);
            let stacks = u64::try_from(members.iter().filter(|&&i| facts[i].stack).count())?;
            recursive_stack |= cyclic && stacks != 0;
            let weight = scaled(stacks, bound, u32::from(cyclic))?;
            let mut suffix = 0;
            let mut local = 0u64;
            let mut outgoing = 0u64;
            for &member in members {
                let fact = &facts[member];
                for &depth in &fact.allocations {
                    local = local
                        .checked_add(scaled(1, bound, depth)?)
                        .context("slot estimate exceeds u64")?;
                }
                for &(callee, depth) in &fact.calls {
                    let other = component_of[callee];
                    if other != id {
                        incoming[other] = true;
                        suffix = suffix.max(chains[other]);
                        outgoing = outgoing
                            .checked_add(scaled(allocations[other], bound, depth)?)
                            .context("slot estimate exceeds u64")?;
                    }
                }
            }
            chains[id] = weight
                .checked_add(suffix)
                .context("slot estimate exceeds u64")?;
            allocations[id] = scaled(local, bound, u32::from(cyclic))?
                .checked_add(outgoing)
                .context("slot estimate exceeds u64")?;
        }
        let chain = chains.into_iter().max().unwrap_or(0);
        let floor = if recursive_stack {
            bound.checked_add(4).context("slot estimate exceeds u64")?
        } else {
            0
        };
        let region_slots = 3.max(chain).max(floor);
        let total = allocations
            .iter()
            .enumerate()
            .filter(|(i, _)| !incoming[*i])
            .try_fold(0u64, |sum, (_, &value)| {
                sum.checked_add(value).context("slot estimate exceeds u64")
            })?;
        let heap_slots = 3.max(total);
        Ok(Slots {
            unwind,
            region_slots,
            heap_slots,
            error: None,
        })
    }

    pub(crate) fn estimates(cmod: &CModule, cleanup: bool, unwinds: &[u32]) -> Result<Vec<Slots>> {
        let facts = module_facts(cmod, cleanup)?;
        let mut graph = DiGraphMap::new();
        for id in 0..facts.len() {
            graph.add_node(id);
        }
        for (id, fact) in facts.iter().enumerate() {
            for &(target, _) in &fact.calls {
                graph.add_edge(id, target, ());
            }
        }
        let components = kosaraju_scc(&graph);
        Ok(unwinds
            .iter()
            .map(|&unwind| {
                estimate_bound(&facts, &graph, &components, unwind).unwrap_or_else(|error| Slots {
                    unwind,
                    region_slots: 3,
                    heap_slots: 3,
                    error: Some(format!("unwind={unwind}: {error:#}")),
                })
            })
            .collect())
    }
}
