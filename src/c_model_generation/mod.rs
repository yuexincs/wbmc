use crate::dataflow_simplification::{
    statement_scalar_def, walk_ssa_expr_uses, walk_ssa_statement_uses, BlockId, ScalarSsa,
    SsaTerminator,
};
use crate::ir::{
    heap_base_name, heap_storage_name, render_c_tokens, zero_of, CExpr, CModule, CStmt, CType,
    DataRegion, Function, HeapAllocKind, LifecycleEvent, LocalKind, OptLevel, SymbolRole,
    STACK_STORAGE,
};
use crate::region_provenance_analysis::{
    StaticLinearLayout, WASI_C_LOW_GUARD_END, WBMC_STATIC_BSS_TAIL,
};
use anyhow::{anyhow, bail, Context, Result};
use genco::{lang::c, quote, quote_in};
use petgraph::algo::kosaraju_scc;
use petgraph::graphmap::DiGraphMap;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

mod region_memory;

const HEADER: &str = include_str!("../../wbmc.h");

fn memcleanup_abort_body() -> String {
    "  wbmc_check_memcleanup();\n  __ESBMC_assume(0u);\n".into()
}

fn runtime_header(
    cmod: &CModule,
    data_slots: usize,
    opt: OptLevel,
    check_memcleanup: bool,
) -> String {
    let mem_pages = cmod.mem_pages;
    let (data_start, data_end) = data_span(&cmod.data_segments);
    let mut s = String::new();
    let _ = write!(
        s,
        "#define WBMC_MEMORY_INITIAL_PAGES {mem_pages}u\n#define WBMC_DATA_SLOTS {data_slots}u\n#define WBMC_DATA_START {data_start}u\n#define WBMC_DATA_END {data_end}u\n"
    );
    if mem_pages > 0 {
        let _ = write!(s, "#define WBMC_MEM_SIZE (65536u * {mem_pages}u)\n");
    } else {
        s.push_str("#define WBMC_MEM_SIZE 1\n");
    }
    if !opt.region() {
        s.push_str("#define WBMC_LINEAR_HEAP\n");
    }
    if opt.region() {
        let _ = write!(
            s,
            "#define WBMC_STATIC_LINEAR_MEMORY\n#define WBMC_LOW_GUARD_END {WASI_C_LOW_GUARD_END}u\n"
        );
    }
    if check_memcleanup {
        s.push_str("#define WBMC_CHECK_MEMCLEANUP\n");
    }
    s.push_str(HEADER);
    s
}

pub(crate) fn run(
    cmod: &mut CModule,
    opt: OptLevel,
    static_layout: Option<&StaticLinearLayout>,
    check_memcleanup: bool,
    bounds: &[u32],
) -> Result<(String, Vec<crate::slots::Slots>)> {
    let main_body = prepare_module_scaffold(cmod, opt, static_layout, check_memcleanup)?;
    let data_slots = if opt.region() {
        cmod.data_segments.len().max(1)
    } else {
        1
    };
    let runtime = runtime_header(cmod, data_slots, opt, check_memcleanup);
    let output = render_module(cmod, &runtime, &main_body, opt, check_memcleanup)?;
    let slots = if bounds.is_empty() {
        Vec::new()
    } else {
        crate::slots::estimates(cmod, check_memcleanup, bounds)?
    };
    Ok((output, slots))
}

fn write_signature(out: &mut String, func: &Function) {
    let params: Vec<_> = func.ssa.symbols.params().collect();
    out.push_str(&render_c_tokens(&quote! {
        $(func.ret.c_name()) $(&func.name)($(if params.is_empty() {
            void
        } else {
            $(for (name, ty) in params join (, ) => $(ty.c_name()) $name)
        }))
    }));
}

fn write_function_definition(out: &mut String, func: &Function, body: &str) {
    write_signature(out, func);
    let mut tokens: c::Tokens = quote!($(" {\n"));
    let locals: Vec<_> = func.ssa.symbols.locals().collect();
    for (name, kind) in &locals {
        match kind {
            LocalKind::Scalar(ty) => {
                quote_in!(tokens => $("  ")$(ty.c_name()) $(*name) = 0;$("\n"));
            }
            LocalKind::PtrU8 => {
                quote_in!(tokens => $("  ")u8* $(*name) = 0;$("\n"));
            }
            LocalKind::StackBuf(size) => {
                quote_in!(tokens => $("  ")u8 $(*name)[$(*size)];$("\n"));
                quote_in!(tokens => $("  ")memset($(*name), 0, sizeof $(*name));$("\n"));
            }
        }
    }
    if !locals.is_empty() {
        tokens.append("\n");
    }
    quote_in!(tokens => $body$("}\n\n"));
    out.push_str(&render_c_tokens(&tokens));
}

fn render_module(
    cmod: &mut CModule,
    runtime: &str,
    main_body: &str,
    opt: OptLevel,
    mut check_memcleanup: bool,
) -> Result<String> {
    let mut out = String::from(runtime);
    out.push('\n');
    for global in &cmod.globals {
        out.push_str(&render_c_tokens(&quote! {
            $(global.ty.c_name()) $(&global.name) = $(&global.init);$("\n")
        }));
    }
    out.push('\n');
    if !cmod.extra_decls.is_empty() {
        out.push_str(&cmod.extra_decls);
        out.push('\n');
    }
    for function in &cmod.functions {
        write_signature(&mut out, function);
        out.push_str(";\n");
    }
    out.push('\n');
    for function in &cmod.functions {
        let mut function = function.clone();
        let mut body = generate_function_c(&mut function, opt, cmod.stack_pointer.as_deref())?;
        if check_memcleanup && function.name == "wbmc_abort" {
            body = memcleanup_abort_body();
            check_memcleanup = false;
        }
        write_function_definition(&mut out, &function, &body);
    }
    out.push_str(&render_c_tokens(&quote! {
        int main(void) {$("\n")$main_body$("  ")return 0;$("\n")}$("\n")
    }));
    Ok(out)
}

pub(crate) fn generate_function_c(
    func: &mut Function,
    opt: OptLevel,
    stack_pointer: Option<&str>,
) -> Result<String> {
    func.ssa.validate()?;
    restore_variable_names(&mut func.ssa)?;
    if opt.scalar() {
        crate::scalar_promotion::cleanup_assignments(&mut func.ssa);
    }
    let mut entries = Vec::new();
    for &block in &func.ssa.reachable {
        for stmt in &func.ssa.blocks[block].statements {
            if let CStmt::Lifecycle(LifecycleEvent::StackEnter { size, .. }) = stmt {
                entries.push(*size);
            }
        }
    }
    let stack_frame = match entries.as_slice() {
        [size] if opt.region() && Some(*size) == func.stack.frame_size => Some(*size),
        _ => None,
    };
    if matches!(opt, OptLevel::Region) {
        if let Some(size) = stack_frame {
            region_memory::forward_stack_values(&mut func.ssa, size);
        }
        crate::scalar_promotion::cleanup_region_assignments(&mut func.ssa);
    }
    let mut writer = FunctionWriter {
        name: &func.name,
        region: opt.region(),
        stack_frame,
        stack_pointer,
        heap_sites: Vec::new(),
    };
    let body = writer.body(&mut func.ssa)?;
    for site in writer.heap_sites {
        func.ssa
            .symbols
            .insert(heap_storage_name(site), LocalKind::PtrU8, SymbolRole::Local)?;
        func.ssa.symbols.insert(
            heap_base_name(site),
            LocalKind::Scalar(CType::U32),
            SymbolRole::Local,
        )?;
    }
    if let Some(size) = stack_frame {
        func.ssa.symbols.insert(
            STACK_STORAGE.to_string(),
            LocalKind::StackBuf(size),
            SymbolRole::Local,
        )?;
    }
    Ok(body)
}

struct FunctionWriter<'a> {
    name: &'a str,
    region: bool,
    stack_frame: Option<u32>,
    stack_pointer: Option<&'a str>,
    heap_sites: Vec<u32>,
}

fn restore_variable_names(ssa: &mut ScalarSsa) -> Result<()> {
    if ssa.symbols.origins.is_empty() {
        return Ok(());
    }
    let mut operations = Vec::with_capacity(ssa.blocks.len());
    for block in &ssa.blocks {
        let mut ops = Vec::new();
        for stmt in &block.statements {
            let mut uses = BTreeSet::new();
            walk_ssa_statement_uses(stmt, &ssa.symbols, &mut |name| {
                uses.insert(name.to_owned());
            });
            ops.push((statement_scalar_def(stmt).map(str::to_owned), uses));
        }
        let mut uses = BTreeSet::new();
        if let Some(expr) = block.terminator.expr() {
            walk_ssa_expr_uses(expr, &ssa.symbols, &mut |name| {
                uses.insert(name.to_owned());
            });
        }
        ops.push((None, uses));
        operations.push(ops);
    }
    let mut live = vec![BTreeSet::<String>::new(); ssa.blocks.len()];
    let outgoing = |id: usize, live: &[BTreeSet<String>]| {
        let mut names = BTreeSet::new();
        for &successor in &ssa.blocks[id].successors {
            names.extend(live[successor].iter().cloned());
            for phi in &ssa.blocks[successor].phis {
                names.extend(
                    phi.incoming
                        .iter()
                        .filter(|(pred, _)| *pred == id)
                        .map(|(_, name)| name.clone()),
                );
            }
        }
        names
    };
    loop {
        let mut changed = false;
        for &id in ssa.reachable.iter().rev() {
            let mut names = outgoing(id, &live);
            for (definition, uses) in operations[id].iter().rev() {
                if let Some(name) = definition {
                    names.remove(name);
                }
                names.extend(uses.iter().cloned());
            }
            for phi in &ssa.blocks[id].phis {
                names.remove(&phi.dest);
            }
            if names != live[id] {
                live[id] = names;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let origin = |name: &str| {
        ssa.symbols
            .origins
            .get(name)
            .cloned()
            .unwrap_or_else(|| name.to_owned())
    };
    let mut blocked = BTreeSet::new();
    let mut check = |definition: &str, live: &BTreeSet<String>| {
        let base = origin(definition);
        if live
            .iter()
            .any(|name| name != definition && origin(name) == base)
        {
            blocked.insert(base);
        }
    };
    for &id in &ssa.reachable {
        let mut names = outgoing(id, &live);
        for (definition, uses) in operations[id].iter().rev() {
            if let Some(name) = definition {
                check(name, &names);
                names.remove(name);
            }
            names.extend(uses.iter().cloned());
        }
        for phi in &ssa.blocks[id].phis {
            check(&phi.dest, &names);
        }
    }
    let versions: Vec<_> = ssa
        .symbols
        .entries
        .iter()
        .filter_map(|(name, symbol)| {
            ssa.symbols
                .origins
                .get(name)
                .map(|base| (name.clone(), base.clone(), symbol.kind))
        })
        .collect();
    let mut kinds = BTreeMap::new();
    for (_, base, kind) in &versions {
        if kinds.insert(base, kind).is_some_and(|old| old != kind)
            || ssa.symbols.entries.get(base).is_some_and(|existing| {
                existing.role != SymbolRole::Parameter || existing.kind != *kind
            })
        {
            blocked.insert(base.clone());
        }
    }
    let mut names = BTreeMap::new();
    for (version, base, kind) in versions {
        let name = if blocked.contains(&base) {
            ssa.symbols.fresh(&format!("{base}_value"), 1)
        } else {
            base
        };
        ssa.symbols.entries.shift_remove(&version);
        if !ssa.symbols.is_parameter(&name) {
            ssa.symbols.insert(name.clone(), kind, SymbolRole::Local)?;
        }
        names.insert(version, name);
    }
    let rename = |name: &mut String| {
        if let Some(replacement) = names.get(name) {
            *name = replacement.clone();
        }
    };
    for block in &mut ssa.blocks {
        for phi in &mut block.phis {
            rename(&mut phi.dest);
            for (_, source) in &mut phi.incoming {
                rename(source);
            }
        }
        block.walk_body_exprs_mut(&mut |expr| match expr {
            CExpr::Sym(name) | CExpr::MemAccess { arr: name, .. } => rename(name),
            _ => {}
        });
        for stmt in &mut block.statements {
            if let CStmt::Lifecycle(
                LifecycleEvent::HeapAlloc { dst, .. } | LifecycleEvent::HeapRealloc { dst, .. },
            ) = stmt
            {
                rename(dst);
            }
        }
    }
    ssa.symbols.origins.clear();
    Ok(())
}

fn block_layout(ssa: &ScalarSsa) -> Vec<BlockId> {
    let mut order = Vec::with_capacity(ssa.reachable.len());
    let mut pending = vec![(None, ssa.reachable.clone())];
    while let Some((header, members)) = pending.pop() {
        if let Some(header) = header {
            order.push(header);
        }
        if members.is_empty() {
            continue;
        }
        let mut graph = DiGraphMap::<BlockId, ()>::new();
        for &block in &members {
            graph.add_node(block);
            for &target in &ssa.blocks[block].successors {
                if members.contains(&target) {
                    graph.add_edge(block, target, ());
                }
            }
        }
        let components: Vec<BTreeSet<_>> = kosaraju_scc(&graph)
            .into_iter()
            .map(|component| component.into_iter().collect())
            .collect();
        let component_of: BTreeMap<_, _> = components
            .iter()
            .enumerate()
            .flat_map(|(index, component)| component.iter().map(move |&block| (block, index)))
            .collect();
        let mut successors = vec![BTreeSet::new(); components.len()];
        let mut indegree = vec![0; components.len()];
        for (source, target, _) in graph.all_edges() {
            let source = component_of[&source];
            let target = component_of[&target];
            if source != target && successors[source].insert(target) {
                indegree[target] += 1;
            }
        }
        let mut ready: BTreeSet<_> = components
            .iter()
            .enumerate()
            .filter(|(index, _)| indegree[*index] == 0)
            .map(|(index, component)| (*component.first().unwrap(), index))
            .collect();
        let mut sorted = Vec::with_capacity(components.len());
        while let Some((_, index)) = ready.pop_first() {
            sorted.push(index);
            for &target in &successors[index] {
                indegree[target] -= 1;
                if indegree[target] == 0 {
                    ready.insert((*components[target].first().unwrap(), target));
                }
            }
        }
        for index in sorted.into_iter().rev() {
            let mut component = components[index].clone();
            let header = component
                .iter()
                .copied()
                .find(|&header| component.iter().all(|&block| ssa.dominates(header, block)))
                .unwrap_or(*component.first().unwrap());
            component.remove(&header);
            pending.push((Some(header), component));
        }
    }
    order
}

impl FunctionWriter<'_> {
    fn edge_copies(
        &mut self,
        ssa: &mut ScalarSsa,
        predecessor: BlockId,
        successor: BlockId,
        out: &mut c::Tokens,
        indent: usize,
    ) -> Result<()> {
        let mut copies = Vec::with_capacity(ssa.blocks[successor].phis.len());
        for phi in &ssa.blocks[successor].phis {
            let source = &phi
                .incoming
                .iter()
                .find(|(pred, _)| *pred == predecessor)
                .ok_or_else(|| {
                    anyhow!("phi `{}` has no incoming edge from {predecessor}", phi.dest)
                })?
                .1;
            if *source == phi.dest {
                continue;
            }
            let kind = ssa.symbols.entries[&phi.dest].kind;
            let temporary = ssa.symbols.fresh("__wbmc_ssa_phi_copy_", 0);
            ssa.symbols
                .insert(temporary.clone(), kind, SymbolRole::Local)?;
            copies.push((temporary, source, &phi.dest));
        }
        let pad = "  ".repeat(indent);
        for (temporary, source, _) in &copies {
            self.write_assignment(&CExpr::sym(temporary), &CExpr::sym(*source), out, &pad);
        }
        for (temporary, _, destination) in copies {
            self.write_assignment(&CExpr::sym(destination), &CExpr::sym(temporary), out, &pad);
        }
        Ok(())
    }

    fn body(&mut self, ssa: &mut ScalarSsa) -> Result<String> {
        let labels: Vec<_> = (0..ssa.blocks.len())
            .map(|block| ssa.symbols.fresh(&format!("__wbmc_ssa_bb_{block}_"), 0))
            .collect();
        let exit_label = ssa.symbols.fresh("__wbmc_ssa_exit_", 0);
        let mut body = c::Tokens::new();
        quote_in!(body => $("  ")goto $(&labels[ssa.entry]);$("\n"));
        let mut blocks = vec![String::new(); ssa.blocks.len()];
        for index in ssa.reachable.clone() {
            let mut body = c::Tokens::new();
            quote_in!(body => $("  ")$(&labels[index]): ;$("\n"));
            for stmt in &ssa.blocks[index].statements {
                self.write(stmt, &mut body, 1)?;
            }
            match &ssa.blocks[index].terminator {
                SsaTerminator::Goto(target) => {
                    let target = *target;
                    self.edge_copies(ssa, index, target, &mut body, 1)?;
                    quote_in!(body => $("  ")goto $(&labels[target]);$("\n"));
                }
                SsaTerminator::Branch {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let then_block = *then_block;
                    let else_block = *else_block;
                    quote_in!(body => $("  ")if ($cond) $("{\n"));
                    self.edge_copies(ssa, index, then_block, &mut body, 2)?;
                    quote_in!(body => $("    ")goto $(&labels[then_block]);$("\n  } else {\n"));
                    self.edge_copies(ssa, index, else_block, &mut body, 2)?;
                    quote_in!(body => $("    ")goto $(&labels[else_block]);$("\n  }\n"));
                }
                SsaTerminator::Return(Some(expr)) => {
                    quote_in!(body => $("  ")return $expr;$("\n"));
                }
                SsaTerminator::Return(None) => quote_in!(body => $("  ")return;$("\n")),
                SsaTerminator::Exit => quote_in!(body => $("  ")goto $(&exit_label);$("\n")),
            }
            blocks[index] = render_c_tokens(&body);
        }
        for index in block_layout(ssa) {
            body.append(&blocks[index]);
        }
        quote_in!(body => $("  ")$exit_label: ;$("\n"));
        Ok(render_c_tokens(&body))
    }

    fn write_assignment(&self, lhs: &CExpr, rhs: &CExpr, out: &mut c::Tokens, pad: &str) {
        quote_in!(*out => $pad$lhs = $rhs;$("\n"));
        if self.region
            && lhs
                .as_sym()
                .is_some_and(|dst| Some(dst) == self.stack_pointer)
        {
            quote_in!(*out => $pad$("wbmc_current_stack_pointer") = $lhs;$("\n"));
        }
    }

    fn write(&mut self, stmt: &CStmt, out: &mut c::Tokens, indent: usize) -> Result<()> {
        let pad = "  ".repeat(indent);
        let expr = match stmt {
            CStmt::Assign { rhs, .. } | CStmt::Expr(rhs) => Some(rhs),
            _ => None,
        };
        let mut source = expr;
        while let Some(CExpr::Cast { e, .. }) = source {
            source = Some(e);
        }
        if matches!(source, Some(CExpr::Call { func, args }) if func == "nondet_int" && args.is_empty()) {
            quote_in!(*out => $(&pad)$("{\n")$(&pad)$("  s32 __wbmc_input_int = nondet_int();\n"));
            if let CStmt::Assign { lhs, rhs } = stmt {
                let mut value = rhs.clone();
                value.walk_mut(&mut |expr| {
                    if matches!(expr, CExpr::Call { .. }) {
                        *expr = CExpr::sym("__wbmc_input_int");
                    }
                });
                self.write_assignment(lhs, &value, out, &format!("{pad}  "));
            }
            quote_in!(*out => $(&pad)$("}\n"));
            return Ok(());
        }
        match stmt {
            CStmt::Lifecycle(event) if self.region => self.lifecycle(event, out, indent)?,
            CStmt::Lifecycle(_) => bail!("unlowered lifecycle event in function `{}`", self.name),
            CStmt::Assign { lhs, rhs } => self.write_assignment(lhs, rhs, out, &pad),
            CStmt::Expr(expr) => quote_in!(*out => $(&pad)$expr;$("\n")),
        }
        Ok(())
    }

    fn lifecycle(
        &mut self,
        event: &LifecycleEvent,
        out: &mut c::Tokens,
        indent: usize,
    ) -> Result<()> {
        let pad = "  ".repeat(indent);
        let callee = event.runtime_callee();
        let (site, dst, mut args) = match event {
            LifecycleEvent::HeapAlloc { site, dst, kind } => {
                let args = match kind {
                    HeapAllocKind::Malloc { size } => vec![size.clone()],
                    HeapAllocKind::Calloc { nmemb, size } => vec![nmemb.clone(), size.clone()],
                };
                (*site, dst, args)
            }
            LifecycleEvent::HeapRealloc {
                site,
                dst,
                addr,
                size,
            } => (*site, dst, vec![addr.clone(), size.clone()]),
            LifecycleEvent::HeapFree { addr } => {
                quote_in!(*out => $pad$callee($addr);$("\n"));
                return Ok(());
            }
            LifecycleEvent::StackEnter { base, size } if Some(*size) == self.stack_frame => {
                quote_in!(*out => $pad$callee($base, $(*size)u, $STACK_STORAGE);$("\n"));
                return Ok(());
            }
            LifecycleEvent::StackExit if self.stack_frame.is_some() => {
                quote_in!(*out => $pad$callee();$("\n"));
                return Ok(());
            }
            _ => bail!("unlowered lifecycle event in function `{}`", self.name),
        };
        self.heap_sites.push(site);
        args.push(CExpr::unary("&", CExpr::sym(heap_storage_name(site))));
        self.write_assignment(&CExpr::sym(dst), &CExpr::call(callee, args), out, &pad);
        self.write_assignment(
            &CExpr::sym(heap_base_name(site)),
            &CExpr::sym(dst),
            out,
            &pad,
        );
        Ok(())
    }
}

fn decimal_data_initializer(bytes: &[u8]) -> String {
    render_c_tokens(&quote!({$(for &byte in bytes join (, ) => $byte)}))
}

fn push_c_string_byte(out: &mut String, byte: u8) {
    match byte {
        b'"' => out.push_str("\\\""),
        b'\\' => out.push_str("\\\\"),
        b'?' => out.push_str("\\?"),
        0x20..=0x7e => out.push(byte as char),
        _ => {
            let _ = write!(out, "\\{byte:03o}");
        }
    }
}

fn string_data_initializer(bytes: &[u8]) -> String {
    debug_assert!(!bytes.is_empty());
    let mut out = String::new();
    for chunk in bytes.chunks(64) {
        out.push_str("  \"");
        for &byte in chunk {
            push_c_string_byte(&mut out, byte);
        }
        out.push_str("\"\n");
    }
    out
}

fn compact_data_initializer(bytes: &[u8]) -> String {
    let decimal = decimal_data_initializer(bytes);
    let string = string_data_initializer(bytes);
    if string.len() < decimal.len() {
        string
    } else {
        decimal
    }
}

fn extend_data_span(bounds: &mut Option<(u32, u32)>, start: u32, end: u32) {
    *bounds = Some(match *bounds {
        Some((lo, hi)) => (lo.min(start), hi.max(end)),
        None => (start, end),
    });
}

fn data_span(segments: &[DataRegion]) -> (u32, u32) {
    let mut bounds = None;
    for data in segments {
        if data.bytes.is_empty() {
            continue;
        }
        let end = data.start.saturating_add(data.bytes.len() as u32);
        extend_data_span(&mut bounds, data.start, end);
    }
    bounds.unwrap_or((0, 0))
}

fn merge_data_segments(segments: &[DataRegion]) -> Result<Option<DataRegion>> {
    let mut bounds: Option<(u32, u32)> = None;
    for segment in segments {
        if segment.bytes.is_empty() {
            continue;
        }
        let len = u32::try_from(segment.bytes.len()).context("data segment is larger than 4GiB")?;
        let seg_end = segment
            .start
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("data segment end overflows a Wasm32 address"))?;
        extend_data_span(&mut bounds, segment.start, seg_end);
    }
    let Some((start, end)) = bounds else {
        return Ok(None);
    };

    let span = usize::try_from(end - start).context("data region does not fit host usize")?;
    let mut image = Vec::new();
    image
        .try_reserve_exact(span)
        .context("failed to allocate merged data region")?;
    image.resize(span, 0);
    for segment in segments {
        if segment.bytes.is_empty() {
            continue;
        }
        let offset = (segment.start - start) as usize;
        image[offset..offset + segment.bytes.len()].copy_from_slice(&segment.bytes);
    }
    Ok(Some(DataRegion {
        start,
        bytes: image,
    }))
}

fn compact_byte_array_decl(name: &str, bytes: &[u8]) -> String {
    format!(
        "u8 {name}[{}] = {};\n",
        bytes.len(),
        compact_data_initializer(bytes)
    )
}

fn prepare_module_scaffold(
    cmod: &mut CModule,
    opt: OptLevel,
    static_layout: Option<&StaticLinearLayout>,
    check_memcleanup: bool,
) -> Result<String> {
    let merged = if opt.region() {
        None
    } else {
        merge_data_segments(&cmod.data_segments)?
    };
    let mut decls = String::new();
    let mut body = c::Tokens::new();
    let data = if opt.region() {
        cmod.data_segments.as_slice()
    } else {
        merged.as_slice()
    };
    for (index, data) in data.iter().enumerate() {
        let name = if opt.region() {
            format!("data{index}")
        } else {
            "data".into()
        };
        decls.push_str(&compact_byte_array_decl(&name, &data.bytes));
        quote_in!(body => $("  ")wbmc_add_data($(data.start)u, $(data.bytes.len() as u32)u, $name);$("\n"));
    }
    if opt.region() {
        let _ = writeln!(decls, "u8 bss[{WBMC_STATIC_BSS_TAIL}];");
    }
    if !opt.region() {
        decls.push_str("void wbmc_init_linear_data(void) {\n");
        if let Some(data) = &merged {
            let n = data.bytes.len() as u32;
            let _ = writeln!(decls, "  {{");
            let _ = writeln!(decls, "    __ESBMC_unroll({n});");
            let _ = writeln!(
                decls,
                "    for (u32 i = 0; i < {n}u; i++) mem[{}u + i] = data[i];",
                data.start
            );
            let _ = writeln!(decls, "  }}");
        } else {
            decls.push_str("  (void)0;\n");
        }
        decls.push_str("}\n");
    }
    cmod.extra_decls = decls;

    if let Some(static_layout) = static_layout {
        quote_in!(body => $("  ")wbmc_bss_start = $(static_layout.bss_start())u;$("\n  ")wbmc_bss_len = $(static_layout.bss_len())u;$("\n  ")wbmc_bss_ptr = bss;$("\n"));
    }
    if !opt.region() && merged.is_some() {
        quote_in!(body => $("  ")wbmc_init_linear_data();$("\n"));
    }
    if let Some(sp) = &cmod.stack_pointer {
        if opt.region() {
            quote_in!(body => $("  ")wbmc_stack_low = wbmc_bss_start + wbmc_bss_len;$("\n  ")wbmc_stack_high = $sp;$("\n  ")wbmc_current_stack_pointer = $sp;$("\n  ")heap_start = $sp;$("\n"));
        }
        quote_in!(body => $("  ")heap_pointer = $sp;$("\n"));
    }
    let args: Vec<CExpr> = cmod.entry_params.iter().map(|t| zero_of(*t)).collect();
    quote_in!(body => $("  ")$(&cmod.entry)($(for arg in &args join (, ) => $arg));$("\n"));
    if check_memcleanup {
        quote_in!(body => $("  ")wbmc_check_memcleanup();$("\n"));
    }
    Ok(render_c_tokens(&body))
}
