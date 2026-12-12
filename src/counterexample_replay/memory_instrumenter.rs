use anyhow::{anyhow, bail, Context, Result};
use std::collections::{HashMap, HashSet};
use walrus::ir::*;
use walrus::{
    ExportItem, FunctionBuilder, FunctionId, FunctionKind, GlobalId, ImportKind, InstrSeqBuilder,
    LocalId, MemoryId, Module, ValType,
};

const SHADOW_PAGES: u64 = (1u64 << 32) / 8 / 65536;
const SH_LOW: i32 = 0xFE;
const SH_STACK_RZ: i32 = 0xF1;
const SH_STACK_DEAD: i32 = 0xF2;

const BASE_HELPERS: &str = "
__rz_oob __rz_uaf __rz_stack_uar __rz_low_addr __rz_double_free __rz_invalid_free
__rz_leak __rz_update __rz_poison __rz_unpoison __rz_check __rz_at_exit";
const HEAP_HELPERS: &str = "raw_alloc __rz_malloc __rz_validate __rz_free __rz_realloc __rz_calloc";

const ALLOCATOR_FUNCS: &[&str] = &[
    "malloc",
    "free",
    "calloc",
    "realloc",
    "aligned_alloc",
    "posix_memalign",
    "memalign",
    "sbrk",
    "__libc_malloc",
    "__libc_free",
    "__libc_realloc",
    "__libc_calloc",
    "dlmalloc",
    "dlfree",
    "dlrealloc",
    "dlcalloc",
    "dlmemalign",
    "dlposix_memalign",
    "dlmalloc_usable_size",
    "dlrealloc_in_place",
    "dlpvalloc",
    "dlvalloc",
    "dlmallopt",
    "dlmalloc_trim",
    "dlmalloc_footprint",
    "dlbulk_free",
    "dlindependent_calloc",
    "dlindependent_comalloc",
    "sys_alloc",
    "tmalloc_small",
    "tmalloc_large",
    "release_unused_segments",
    "sys_trim",
    "dispose_chunk",
    "try_realloc_chunk",
    "internal_memalign",
    "prepend_alloc",
    "add_segment",
    "init_top",
    "init_bins",
    "mmap_alloc",
    "mmap_resize",
    "try_init_allocator",
    "internal_realloc",
];

const LOAD_TOLERANT_FUNCS: &[&str] = &[
    "strlen",
    "strnlen",
    "strchr",
    "strchrnul",
    "__strchrnul",
    "strrchr",
    "memchr",
    "memrchr",
    "strcmp",
    "strncmp",
    "memcmp",
    "strcpy",
    "__stpcpy",
    "stpcpy",
    "strncpy",
    "__stpncpy",
    "stpncpy",
    "strcat",
    "strncat",
    "strspn",
    "strcspn",
    "strstr",
    "strpbrk",
    "strlcpy",
    "strlcat",
    "strcasecmp",
    "strncasecmp",
    "strtok",
    "strtok_r",
    "strdup",
    "strndup",
    "wcslen",
    "twobyte_strstr",
    "threebyte_strstr",
    "fourbyte_strstr",
    "twoway_strstr",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstrumentationOptions {
    pub heap_redzone: i32,
    pub stack_redzone: i32,
    pub instrument_heap: bool,
    pub instrument_stack: bool,
    pub detect_stack_use_after_return: bool,
    pub low_guard: Option<u32>,
}

impl Default for InstrumentationOptions {
    fn default() -> Self {
        Self {
            heap_redzone: 4096,
            stack_redzone: 64,
            instrument_heap: true,
            instrument_stack: true,
            detect_stack_use_after_return: true,
            low_guard: None,
        }
    }
}

#[derive(Debug)]
pub struct InstrumentationReport {
    pub messages: Vec<String>,
}

struct Runtime {
    poison: FunctionId,
    unpoison: FunctionId,
    check: FunctionId,
    live: GlobalId,
    live_base: GlobalId,
    at_exit: FunctionId,
    heap: Option<[FunctionId; 4]>,
}

pub fn instrument_module(
    module: &mut Module,
    options: &InstrumentationOptions,
) -> Result<InstrumentationReport> {
    validate_options(options)?;
    let mem0 = module
        .memories
        .iter()
        .next()
        .map(|m| m.id())
        .ok_or_else(|| anyhow!("input wasm has no linear memory"))?;

    let mut messages = Vec::new();

    let shadow = module
        .memories
        .add_local(false, false, SHADOW_PAGES, Some(SHADOW_PAGES), None);
    let live = add_tmp_global(module, ValType::I32);
    let live_base = add_tmp_global(module, ValType::I32);
    let raw_alloc = options
        .instrument_heap
        .then(|| find_func_named(module, &["dlmalloc", "malloc", "__libc_malloc"]))
        .flatten();
    let functions = install_runtime(
        module,
        [mem0, shadow],
        [live, live_base],
        raw_alloc,
        options.heap_redzone,
    )?;
    let rt = Runtime {
        poison: functions["__rz_poison"],
        unpoison: functions["__rz_unpoison"],
        check: functions["__rz_check"],
        live,
        live_base,
        at_exit: functions["__rz_at_exit"],
        heap: raw_alloc.map(|_| {
            [
                functions["__rz_malloc"],
                functions["__rz_free"],
                functions["__rz_realloc"],
                functions["__rz_calloc"],
            ]
        }),
    };

    let low_end = options
        .low_guard
        .unwrap_or_else(|| lowest_data_offset(module, mem0).min(1024));
    if low_end >= 8 {
        module.data.add(
            walrus::DataKind::Active {
                memory: shadow,
                offset: walrus::ConstExpr::Value(Value::I32(0)),
            },
            vec![SH_LOW as u8; (low_end / 8) as usize],
        );
    }
    if !options.instrument_heap {
        messages.push("heap_instrumented=false reason=disabled".into());
    } else if instrument_heap(module, &rt).is_none() {
        messages.push("heap_instrumented=false reason=malloc_missing".into());
    }

    if options.instrument_stack {
        if let Some(sp) = find_stack_pointer(module) {
            let (frames, dynamic) = analyze_stack_frames(module, sp);
            let uar = options.detect_stack_use_after_return && dynamic == 0;
            if dynamic > 0 && options.detect_stack_use_after_return {
                messages.push(format!(
                    "stack_uar=false reason=dynamic_stack functions={dynamic}"
                ));
            }
            instrument_stack(module, sp, &frames, &rt, options.stack_redzone, uar);
        } else {
            messages.push("stack_instrumented=false reason=stack_pointer_missing".into());
        }
    } else {
        messages.push("stack_instrumented=false reason=disabled".into());
    }

    if !install_exit_hooks(module, &rt) {
        messages.push("exit_hooks=false".into());
    }

    let tolerant = instrument_load_store(module, mem0, &rt);
    if tolerant != 0 {
        messages.push(format!("libc_unchecked_loads={tolerant}"));
    }

    Ok(InstrumentationReport { messages })
}

pub(super) fn validate_redzone(redzone: i32) -> Result<()> {
    if redzone < 16 || redzone % 16 != 0 {
        bail!("must be a positive multiple of 16");
    }
    Ok(())
}

fn validate_options(options: &InstrumentationOptions) -> Result<()> {
    for (name, redzone) in [
        ("heap", options.heap_redzone),
        ("stack", options.stack_redzone),
    ] {
        validate_redzone(redzone)
            .map_err(|error| anyhow!("{name} redzone {error}, got {redzone}"))?;
    }
    Ok(())
}

fn lowest_data_offset(module: &Module, mem0: MemoryId) -> u32 {
    let mut low = u32::MAX;
    for d in module.data.iter() {
        if let walrus::DataKind::Active { memory, offset } = &d.kind {
            if *memory == mem0 {
                if let walrus::ConstExpr::Value(Value::I32(off)) = offset {
                    low = low.min(*off as u32);
                }
            }
        }
    }
    if low == u32::MAX {
        1024
    } else {
        low & !7
    }
}

fn find_func_named(module: &Module, names: &[&str]) -> Option<FunctionId> {
    names.iter().find_map(|name| module.funcs.by_name(name))
}

fn instrument_heap(module: &mut Module, rt: &Runtime) -> Option<()> {
    find_func_named(module, &["dlmalloc", "malloc", "__libc_malloc"])?;
    let [rz_malloc, rz_free, rz_realloc, rz_calloc] = rt.heap?;

    let replacements: Vec<(FunctionId, FunctionId)> = module
        .funcs
        .iter()
        .filter_map(|function| {
            let replacement = match function.name.as_deref()? {
                "malloc" | "__libc_malloc" => rz_malloc,
                "free" | "__libc_free" => rz_free,
                "realloc" | "__libc_realloc" => rz_realloc,
                "calloc" | "__libc_calloc" => rz_calloc,
                _ => return None,
            };
            Some((function.id(), replacement))
        })
        .collect();
    let skip: Vec<FunctionId> = module
        .funcs
        .iter()
        .filter(|f| {
            f.name
                .as_deref()
                .map(|n| n.starts_with("__rz_") || ALLOCATOR_FUNCS.contains(&n))
                .unwrap_or(false)
        })
        .map(|f| f.id())
        .collect();
    replace_calls_everywhere(module, &replacements, &skip);
    for exp in module.exports.iter_mut() {
        if let ExportItem::Function(f) = &mut exp.item {
            *f = replacement_targets(&replacements, *f).next().unwrap_or(*f);
        }
    }
    for el in module.elements.iter_mut() {
        if let walrus::ElementItems::Functions(items) = &mut el.items {
            for f in items.iter_mut() {
                *f = replacement_targets(&replacements, *f).next().unwrap_or(*f);
            }
        }
    }
    Some(())
}

fn replacement_targets(
    replacements: &[(FunctionId, FunctionId)],
    mut function: FunctionId,
) -> impl Iterator<Item = FunctionId> + '_ {
    replacements.iter().filter_map(move |&(from, to)| {
        (from == function)
            .then_some(to)
            .inspect(|target| function = *target)
    })
}

fn instruction_sequences(
    func: &walrus::LocalFunction,
    seq_id: InstrSeqId,
    postorder: bool,
) -> Vec<InstrSeqId> {
    struct Sequences {
        ids: Vec<InstrSeqId>,
        postorder: bool,
    }
    impl<'a> Visitor<'a> for Sequences {
        fn start_instr_seq(&mut self, seq: &'a InstrSeq) {
            if !self.postorder {
                self.ids.push(seq.id());
            }
        }
        fn end_instr_seq(&mut self, seq: &'a InstrSeq) {
            if self.postorder {
                self.ids.push(seq.id());
            }
        }
    }
    let mut sequences = Sequences {
        ids: Vec::new(),
        postorder,
    };
    dfs_in_order(&mut sequences, func, seq_id);
    sequences.ids
}

struct FrameInfo {
    func: FunctionId,
    size: i32,
    leaf: bool,
}

fn find_stack_pointer(module: &Module) -> Option<GlobalId> {
    module
        .globals
        .iter()
        .filter(|g| g.ty == ValType::I32 && g.mutable)
        .min_by_key(|g| g.name.as_deref() != Some("__stack_pointer"))
        .map(|g| g.id())
}

fn analyze_stack_frames(module: &Module, sp: GlobalId) -> (Vec<FrameInfo>, usize) {
    let mut out = Vec::new();
    let mut dynamic = 0;
    for f in module.funcs.iter() {
        if f.name
            .as_deref()
            .map(|n| n.starts_with("__rz_"))
            .unwrap_or(false)
        {
            continue;
        }
        if let FunctionKind::Local(lf) = &f.kind {
            let sequences = instruction_sequences(lf, lf.entry_block(), false);
            let adjusts: Vec<_> = sequences
                .iter()
                .flat_map(|seq| sp_adjusts_in_seq(&lf.block(*seq).instrs, sp))
                .collect();
            let frame = adjusts
                .iter()
                .flatten()
                .find_map(|a| a.is_sub.then_some((a.n, false)))
                .or_else(|| {
                    if !adjusts.is_empty() {
                        return None;
                    }
                    sequences
                        .iter()
                        .find_map(|seq| find_leaf_frame(&lf.block(*seq).instrs, sp))
                        .map(|n| (n, true))
                });
            let n = if let Some((size, leaf)) = frame {
                out.push(FrameInfo {
                    func: f.id(),
                    size,
                    leaf,
                });
                size
            } else {
                -1
            };
            if !adjusts
                .iter()
                .all(|adj| adj.as_ref().is_some_and(|a| a.n == n))
            {
                dynamic += 1;
            }
        }
    }
    (out, dynamic)
}

fn find_leaf_frame(instrs: &[(Instr, InstrLocId)], sp: GlobalId) -> Option<i32> {
    for (i, (instr, _)) in instrs.iter().enumerate() {
        if !matches!(instr, Instr::GlobalGet(GlobalGet { global }) if *global == sp) {
            continue;
        }
        let mut n: Option<i32> = None;
        let mut j = i + 1;
        while j < instrs.len() {
            match &instrs[j].0 {
                Instr::LocalGet(_) | Instr::LocalSet(_) | Instr::LocalTee(_) => {}
                Instr::Const(Const {
                    value: Value::I32(v),
                }) if n.is_none() && *v > 0 => n = Some(*v),
                Instr::Binop(Binop {
                    op: BinaryOp::I32Sub,
                }) if n.is_some() => return n,
                _ => break,
            }
            j += 1;
        }
    }
    None
}

struct SpAdjust {
    start: usize,
    const_idx: usize,
    set_idx: usize,
    n: i32,
    is_sub: bool,
}

fn parse_sp_adjust(
    instrs: &[(Instr, InstrLocId)],
    set_idx: usize,
    sp: GlobalId,
) -> Option<SpAdjust> {
    let mut k = set_idx;
    let mut start = set_idx;
    let mut const_idx: Option<usize> = None;
    let mut n = 0;
    let mut is_sub: Option<bool> = None;
    let mut saw_sp_get = false;
    while k > 0 {
        k -= 1;
        match &instrs[k].0 {
            Instr::LocalGet(_) | Instr::LocalSet(_) | Instr::LocalTee(_) => start = k,
            Instr::Const(Const {
                value: Value::I32(v),
            }) => {
                if const_idx.is_some() {
                    break;
                }
                const_idx = Some(k);
                n = *v;
                start = k;
            }
            Instr::Binop(Binop { op }) if matches!(op, BinaryOp::I32Sub | BinaryOp::I32Add) => {
                if is_sub.is_some() {
                    break;
                }
                is_sub = Some(matches!(op, BinaryOp::I32Sub));
                start = k;
            }
            Instr::GlobalGet(GlobalGet { global }) if *global == sp => {
                start = k;
                saw_sp_get = true;
                break;
            }
            _ => break,
        }
    }
    let const_idx = const_idx?;
    let is_sub = is_sub?;
    if n <= 0 || (is_sub && !saw_sp_get) {
        return None;
    }
    Some(SpAdjust {
        start,
        const_idx,
        set_idx,
        n,
        is_sub,
    })
}

fn sp_adjusts_in_seq(
    instrs: &[(Instr, InstrLocId)],
    sp: GlobalId,
) -> impl Iterator<Item = Option<SpAdjust>> + '_ {
    instrs
        .iter()
        .enumerate()
        .filter(move |(_, (instr, _))| {
            matches!(instr, Instr::GlobalSet(GlobalSet { global }) if *global == sp)
        })
        .map(move |(i, _)| parse_sp_adjust(instrs, i, sp))
}

fn instrument_stack(
    module: &mut Module,
    sp: GlobalId,
    frames: &[FrameInfo],
    rt: &Runtime,
    rz: i32,
    uar: bool,
) {
    for fr in frames {
        let results = module
            .types
            .get(module.funcs.get(fr.func).ty())
            .results()
            .to_vec();
        let body_type = InstrSeqType::new(&mut module.types, &[], &results);
        if let FunctionKind::Local(lf) = &mut module.funcs.get_mut(fr.func).kind {
            FrameLayout {
                frame: fr,
                sp,
                rz,
                rt,
                uar,
            }
            .rewrite(lf, body_type);
        }
    }
}

fn rewrite_nested_sequences(
    func: &mut walrus::LocalFunction,
    seq_id: InstrSeqId,
    rewrite: &mut impl FnMut(Vec<(Instr, InstrLocId)>, &mut InstrSeqBuilder<'_>),
) {
    for seq in instruction_sequences(func, seq_id, true) {
        let old = std::mem::take(&mut func.block_mut(seq).instrs);
        rewrite(old, &mut func.builder_mut().instr_seq(seq));
    }
}

struct FrameLayout<'a> {
    frame: &'a FrameInfo,
    sp: GlobalId,
    rz: i32,
    rt: &'a Runtime,
    uar: bool,
}

impl FrameLayout<'_> {
    fn address(&self, seq: &mut InstrSeqBuilder<'_>, redzone: bool) {
        seq.global_get(self.sp);
        if self.frame.leaf {
            seq.i32_const(self.frame.size + if redzone { self.rz } else { 0 })
                .binop(BinaryOp::I32Sub);
        } else if redzone {
            seq.i32_const(self.frame.size).binop(BinaryOp::I32Add);
        }
    }

    fn enter(&self, seq: &mut InstrSeqBuilder<'_>) {
        if self.frame.leaf {
            seq.global_get(self.sp)
                .i32_const(self.rz)
                .binop(BinaryOp::I32Sub)
                .global_set(self.sp);
            seq.global_get(self.sp)
                .i32_const(self.rz)
                .i32_const(SH_STACK_RZ)
                .call(self.rt.poison);
        }
        self.address(seq, false);
        seq.i32_const(self.frame.size).call(self.rt.unpoison);
        self.address(seq, true);
        seq.i32_const(self.rz)
            .i32_const(SH_STACK_RZ)
            .call(self.rt.poison);
    }

    fn exit(&self, seq: &mut InstrSeqBuilder<'_>) {
        self.address(seq, self.frame.leaf || !self.uar);
        if self.uar {
            seq.i32_const(self.frame.size + self.rz)
                .i32_const(SH_STACK_DEAD)
                .call(self.rt.poison);
        } else {
            seq.i32_const(self.rz).call(self.rt.unpoison);
        }
        if self.frame.leaf {
            seq.global_get(self.sp).i32_const(self.rz);
            if self.uar {
                seq.i32_const(SH_STACK_DEAD).call(self.rt.poison);
            } else {
                seq.call(self.rt.unpoison);
            }
            seq.global_get(self.sp)
                .i32_const(self.rz)
                .binop(BinaryOp::I32Add)
                .global_set(self.sp);
        }
    }

    fn rewrite(&self, func: &mut walrus::LocalFunction, body_type: InstrSeqType) {
        if self.frame.leaf {
            self.rewrite_leaf(func, body_type);
            return;
        }
        let entry = func.entry_block();
        rewrite_nested_sequences(func, entry, &mut |old, new| {
            let adjusts: Vec<_> = sp_adjusts_in_seq(&old, self.sp)
                .flatten()
                .filter(|a| a.n == self.frame.size)
                .collect();
            let mut i = 0;
            while i < old.len() {
                if let Some(a) = adjusts.iter().find(|a| a.start == i) {
                    if !a.is_sub {
                        self.exit(new);
                    }
                    for (k, instr) in old.iter().enumerate().take(a.set_idx + 1).skip(a.start) {
                        if k == a.const_idx {
                            new.i32_const(self.frame.size + self.rz);
                        } else {
                            new.instrs_mut().push(instr.clone());
                        }
                    }
                    if a.is_sub {
                        self.enter(new);
                    }
                    i = a.set_idx + 1;
                } else {
                    new.instrs_mut().push(old[i].clone());
                    i += 1;
                }
            }
        });
    }

    fn rewrite_leaf(&self, func: &mut walrus::LocalFunction, body_type: InstrSeqType) {
        struct RetargetExit {
            entry: InstrSeqId,
            body: InstrSeqId,
        }
        impl VisitorMut for RetargetExit {
            fn visit_instr_seq_id_mut(&mut self, id: &mut InstrSeqId) {
                if *id == self.entry {
                    *id = self.body;
                }
            }

            fn visit_br_mut(&mut self, branch: &mut Br) {
                self.visit_instr_seq_id_mut(&mut branch.block);
            }

            fn visit_br_if_mut(&mut self, branch: &mut BrIf) {
                self.visit_instr_seq_id_mut(&mut branch.block);
            }

            fn visit_br_table_mut(&mut self, branch: &mut BrTable) {
                for block in &mut branch.blocks {
                    self.visit_instr_seq_id_mut(block);
                }
                self.visit_instr_seq_id_mut(&mut branch.default);
            }
        }
        let entry = func.entry_block();
        let old = std::mem::take(&mut func.block_mut(entry).instrs);
        let body = func.builder_mut().dangling_instr_seq(body_type).id();
        func.block_mut(body).instrs = old;
        dfs_pre_order_mut(&mut RetargetExit { entry, body }, func, body);
        rewrite_nested_sequences(func, body, &mut |old, new| {
            for (instr, loc) in old {
                match instr {
                    Instr::Return(_) => {
                        new.br(body);
                    }
                    Instr::ReturnCall(_)
                    | Instr::ReturnCallIndirect(_)
                    | Instr::ReturnCallRef(_) => {
                        self.exit(new);
                        new.instrs_mut().push((instr, loc));
                    }
                    _ => new.instrs_mut().push((instr, loc)),
                }
            }
        });
        let mut seq = func.builder_mut().instr_seq(entry);
        self.enter(&mut seq);
        seq.instr(Block { seq: body });
        self.exit(&mut seq);
    }
}

fn install_exit_hooks(module: &mut Module, rt: &Runtime) -> bool {
    let at_exit = rt.at_exit;
    let mut installed = false;

    if let Some(main_id) = find_func_named(module, &["__original_main"]) {
        let ty = module.types.get(module.funcs.get(main_id).ty()).clone();
        if ty.params().is_empty() && ty.results() == [ValType::I32] {
            let mut b = FunctionBuilder::new(&mut module.types, &[], &[ValType::I32]);
            b.name("__rz_main".to_string());
            b.func_body()
                .global_get(rt.live)
                .global_set(rt.live_base)
                .call(main_id);
            let wrapper = b.finish(vec![], &mut module.funcs);
            replace_calls_everywhere(module, &[(main_id, wrapper)], &[wrapper]);
            installed = true;
        }
    }

    let start_export = module
        .exports
        .iter()
        .find(|e| e.name == "_start")
        .map(|e| (e.id(), e.item));
    if let Some((eid, ExportItem::Function(start_id))) = start_export {
        let mut b = FunctionBuilder::new(&mut module.types, &[], &[]);
        b.name("__rz_start".to_string());
        b.func_body().call(start_id).call(at_exit);
        let wrapper = b.finish(vec![], &mut module.funcs);
        module.exports.get_mut(eid).item = ExportItem::Function(wrapper);
        installed = true;
    }

    if let Some(abort_id) = find_func_named(module, &["abort"]) {
        let ty = module.types.get(module.funcs.get(abort_id).ty()).clone();
        if ty.params().is_empty() && ty.results().is_empty() {
            let mut b = FunctionBuilder::new(&mut module.types, &[], &[]);
            b.name("__rz_abort".to_string());
            b.func_body().call(at_exit).call(abort_id);
            let wrapper = b.finish(vec![], &mut module.funcs);
            replace_calls_everywhere(module, &[(abort_id, wrapper)], &[wrapper]);
            installed = true;
        }
    }

    let proc_exit = module.imports.iter().find_map(|imp| match imp.kind {
        ImportKind::Function(fid) if imp.name == "proc_exit" => Some(fid),
        _ => None,
    });
    if let Some(pe) = proc_exit {
        let code = module.locals.add(ValType::I32);
        let mut b = FunctionBuilder::new(&mut module.types, &[ValType::I32], &[]);
        b.name("__rz_proc_exit".to_string());
        b.func_body().call(at_exit).local_get(code).call(pe);
        let wrapper = b.finish(vec![code], &mut module.funcs);
        replace_calls_everywhere(module, &[(pe, wrapper)], &[wrapper]);
        installed = true;
    }
    installed
}

fn replace_calls_everywhere(
    module: &mut Module,
    replacements: &[(FunctionId, FunctionId)],
    except: &[FunctionId],
) {
    struct ReplaceCalls<'a>(&'a [(FunctionId, FunctionId)]);
    impl VisitorMut for ReplaceCalls<'_> {
        fn visit_call_mut(&mut self, call: &mut Call) {
            call.func = replacement_targets(self.0, call.func)
                .last()
                .unwrap_or(call.func);
        }
    }
    for (fid, lf) in module.funcs.iter_local_mut() {
        if !except.contains(&fid) {
            let entry = lf.entry_block();
            dfs_pre_order_mut(&mut ReplaceCalls(replacements), lf, entry);
        }
    }
}

struct Temps {
    addr: GlobalId,
    i32: GlobalId,
    i64: GlobalId,
    f32: GlobalId,
    f64: GlobalId,
    v128: GlobalId,
}

fn add_tmp_global(module: &mut Module, ty: ValType) -> GlobalId {
    let init = match ty {
        ValType::I32 => Value::I32(0),
        ValType::I64 => Value::I64(0),
        ValType::F32 => Value::F32(0.0),
        ValType::F64 => Value::F64(0.0),
        ValType::V128 => Value::V128(0),
        _ => Value::I32(0),
    };
    module
        .globals
        .add_local(ty, true, false, walrus::ConstExpr::Value(init))
}

fn instrument_load_store(module: &mut Module, mem0: MemoryId, rt: &Runtime) -> usize {
    let temps = Temps {
        addr: add_tmp_global(module, ValType::I32),
        i32: add_tmp_global(module, ValType::I32),
        i64: add_tmp_global(module, ValType::I64),
        f32: add_tmp_global(module, ValType::F32),
        f64: add_tmp_global(module, ValType::F64),
        v128: add_tmp_global(module, ValType::V128),
    };
    let mut tolerant = 0usize;
    for function in module.funcs.iter_mut() {
        let name = function.name.as_deref().unwrap_or("");
        if name.starts_with("__rz_") || ALLOCATOR_FUNCS.contains(&name) {
            continue;
        }
        let skip_loads = LOAD_TOLERANT_FUNCS.contains(&name);
        if let FunctionKind::Local(lf) = &mut function.kind {
            let entry = lf.entry_block();
            rewrite_nested_sequences(lf, entry, &mut |old, new| {
                for instr in old {
                    match &instr.0 {
                        Instr::Load(load) if load.memory == mem0 => {
                            if skip_loads {
                                tolerant += 1;
                            } else {
                                push_check(
                                    new,
                                    &temps,
                                    rt.check,
                                    load.arg.offset,
                                    load.kind.width() as i32,
                                );
                            }
                        }
                        Instr::Store(store) if store.memory == mem0 => {
                            let vt = store_value_tmp(&temps, &store.kind);
                            new.global_set(vt);
                            push_check(
                                new,
                                &temps,
                                rt.check,
                                store.arg.offset,
                                store.kind.width() as i32,
                            );
                            new.global_get(vt);
                        }
                        _ => {}
                    }
                    new.instrs_mut().push(instr);
                }
            });
        }
    }
    tolerant
}

fn push_check(
    out: &mut InstrSeqBuilder<'_>,
    temps: &Temps,
    check: FunctionId,
    offset: u64,
    size: i32,
) {
    out.global_set(temps.addr).global_get(temps.addr);
    if offset != 0 {
        out.i32_const(offset as u32 as i32).binop(BinaryOp::I32Add);
    }
    out.i32_const(size).call(check).global_get(temps.addr);
}

fn store_value_tmp(temps: &Temps, kind: &StoreKind) -> GlobalId {
    match kind {
        StoreKind::I32 { .. } | StoreKind::I32_8 { .. } | StoreKind::I32_16 { .. } => temps.i32,
        StoreKind::I64 { .. }
        | StoreKind::I64_8 { .. }
        | StoreKind::I64_16 { .. }
        | StoreKind::I64_32 { .. } => temps.i64,
        StoreKind::F32 => temps.f32,
        StoreKind::F64 => temps.f64,
        StoreKind::V128 => temps.v128,
    }
}

struct Remap {
    functions: HashMap<FunctionId, FunctionId>,
    locals: HashMap<LocalId, LocalId>,
    memories: HashMap<MemoryId, MemoryId>,
    globals: HashMap<GlobalId, GlobalId>,
}

fn install_runtime(
    module: &mut Module,
    memories: [MemoryId; 2],
    globals: [GlobalId; 2],
    allocator: Option<FunctionId>,
    redzone: i32,
) -> Result<HashMap<String, FunctionId>> {
    let redzone = if allocator.is_some() { redzone } else { 0 };
    let overhead = i64::from(redzone) * 2;
    let text = include_str!("runtime.wat")
        .replace("@RZ@", &redzone.to_string())
        .replace("@RZ2@", &overhead.to_string())
        .replace(
            "@MAX_ALLOC@",
            &((i64::from(u32::MAX) - overhead) & !7).to_string(),
        );
    let template = Module::from_buffer(&wat::parse_str(text)?)?;
    let selected = BASE_HELPERS
        .split_whitespace()
        .chain(
            allocator
                .iter()
                .flat_map(|_| HEAP_HELPERS.split_whitespace()),
        )
        .map(|name| {
            template
                .funcs
                .by_name(name)
                .with_context(|| format!("runtime helper missing: {name}"))
        })
        .collect::<Result<HashSet<_>>>()?;
    let mut remap = Remap {
        functions: HashMap::new(),
        locals: template
            .locals
            .iter()
            .map(|l| (l.id(), module.locals.add(l.ty())))
            .collect(),
        memories: template
            .memories
            .iter()
            .map(|m| m.id())
            .zip(memories)
            .collect(),
        globals: template
            .globals
            .iter()
            .map(|g| g.id())
            .zip(globals)
            .collect(),
    };
    for function in template.funcs.iter().filter(|f| selected.contains(&f.id())) {
        let id = match &function.kind {
            FunctionKind::Import(_) => allocator.context("runtime allocator binding missing")?,
            FunctionKind::Local(local) => {
                let ty = template.types.get(function.ty());
                let mut builder =
                    FunctionBuilder::new(&mut module.types, ty.params(), ty.results());
                builder.name(
                    function
                        .name
                        .clone()
                        .context("runtime helper has no name")?,
                );
                copy_sequences(local, &mut builder, &remap);
                builder.finish(
                    local.args.iter().map(|a| remap.locals[a]).collect(),
                    &mut module.funcs,
                )
            }
            _ => bail!("unsupported runtime function"),
        };
        remap.functions.insert(function.id(), id);
    }
    Ok(template
        .funcs
        .iter()
        .filter(|f| selected.contains(&f.id()))
        .map(|f| (f.name.clone().unwrap(), remap.functions[&f.id()]))
        .collect())
}

fn copy_sequences(source: &walrus::LocalFunction, builder: &mut FunctionBuilder, remap: &Remap) {
    let order = instruction_sequences(source, source.entry_block(), false);
    let mut sequences = HashMap::from([(source.entry_block(), builder.func_body_id())]);
    for &id in order.iter().skip(1) {
        sequences.insert(id, builder.dangling_instr_seq(source.block(id).ty).id());
    }
    for id in order {
        let mut instructions = source.block(id).instrs.clone();
        for (instruction, location) in &mut instructions {
            *location = InstrLocId::default();
            match instruction {
                Instr::Block(Block { seq }) | Instr::Loop(Loop { seq }) => *seq = sequences[seq],
                Instr::IfElse(IfElse {
                    consequent,
                    alternative,
                }) => {
                    *consequent = sequences[consequent];
                    *alternative = sequences[alternative];
                }
                Instr::Br(Br { block }) | Instr::BrIf(BrIf { block }) => *block = sequences[block],
                Instr::Call(Call { func }) => *func = remap.functions[func],
                Instr::LocalGet(LocalGet { local })
                | Instr::LocalSet(LocalSet { local })
                | Instr::LocalTee(LocalTee { local }) => *local = remap.locals[local],
                Instr::GlobalGet(GlobalGet { global }) | Instr::GlobalSet(GlobalSet { global }) => {
                    *global = remap.globals[global];
                }
                Instr::Load(Load { memory, .. }) | Instr::Store(Store { memory, .. }) => {
                    *memory = remap.memories[memory];
                }
                _ => {}
            }
        }
        builder
            .instr_seq(sequences[&id])
            .instrs_mut()
            .extend(instructions);
    }
}
