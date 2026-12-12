use crate::dataflow_simplification::ScalarSsa;
use crate::ir::{
    callee_linear_memory_effect, ranges_overlap, CExpr, CStmt, CType,
    LinearMemoryEffect, LocalKind, STACK_STORAGE,
};
use std::collections::BTreeSet;

#[derive(Clone)]
struct CellValue {
    offset: i64,
    ty: CType,
    value: CExpr,
}

fn cell(expr: &CExpr, size: u32) -> Option<(i64, CType)> {
    let CExpr::MemAccess { ty, arr, index } = expr else {
        return None;
    };
    if arr != STACK_STORAGE || matches!(ty, CType::F32 | CType::F64 | CType::Void) {
        return None;
    }
    let (offset, index_ty) = index.as_int()?;
    (index_ty == CType::U32 && offset.checked_add(u64::from(ty.size()))? <= u64::from(size))
        .then_some((offset as i64, *ty))
}

fn unsafe_effect(expr: &CExpr) -> bool {
    let mut unsafe_effect = false;
    expr.walk(&mut |expr| {
        unsafe_effect |= match expr {
            CExpr::Call { func, .. } => {
                callee_linear_memory_effect(func) != LinearMemoryEffect::None
            }
            CExpr::Unary { op, .. } => !matches!(*op, "+" | "-" | "!" | "~"),
            CExpr::Binary { op, .. } => !matches!(
                *op,
                "+" | "-"
                    | "*"
                    | "/"
                    | "%"
                    | "<<"
                    | ">>"
                    | "&"
                    | "|"
                    | "^"
                    | "<"
                    | "<="
                    | ">"
                    | ">="
                    | "=="
                    | "!="
                    | "&&"
                    | "||"
            ),
            CExpr::ResolvedPtr { .. } => true,
            _ => false,
        };
    });
    unsafe_effect
}

fn replace_reads(expr: &mut CExpr, size: u32, values: &[CellValue]) {
    expr.walk_mut(&mut |expr| {
        if let Some((offset, ty)) = cell(expr, size) {
            if let Some(value) = values.iter().find(|v| v.offset == offset && v.ty == ty) {
                *expr = value.value.clone();
            }
        }
    });
}

fn mentions(expr: &CExpr, name: &str) -> bool {
    let mut found = false;
    expr.walk(&mut |expr| found |= expr.as_sym() == Some(name));
    found
}

pub(super) fn forward_stack_values(ssa: &mut ScalarSsa, size: u32) {
    let mut address_taken = BTreeSet::new();
    for &block in &ssa.reachable {
        ssa.blocks[block].walk_body_exprs(&mut |expr| {
            if let CExpr::Unary { op: "&", e } = expr {
                e.walk(&mut |expr| {
                    if let CExpr::Sym(name) = expr {
                        address_taken.insert(name.clone());
                    }
                });
            }
        });
    }
    for &block in &ssa.reachable {
        let mut values: Vec<CellValue> = Vec::new();
        for stmt in &mut ssa.blocks[block].statements {
            let mut barrier = matches!(stmt, CStmt::Lifecycle(_));
            stmt.for_each_expr(&mut |expr| barrier |= unsafe_effect(expr));
            if barrier {
                values.clear();
                continue;
            }
            match stmt {
                CStmt::Assign { lhs, rhs } => {
                    let loaded = cell(rhs, size);
                    replace_reads(rhs, size, &values);
                    if let CExpr::Sym(dst) = lhs {
                        values.retain(|v| !mentions(&v.value, dst));
                        if let Some((offset, ty)) = loaded {
                            if !address_taken.contains(dst)
                                && ssa
                                    .symbols
                                    .entries
                                    .get(dst)
                                    .is_some_and(|s| s.kind == LocalKind::Scalar(ty))
                            {
                                values.retain(|v| v.offset != offset || v.ty != ty);
                                values.push(CellValue {
                                    offset,
                                    ty,
                                    value: CExpr::sym(dst.clone()),
                                });
                            }
                        }
                    } else if let Some((offset, ty)) = cell(lhs, size) {
                        values
                            .retain(|v| !ranges_overlap(v.offset, v.ty.size(), offset, ty.size()));
                        let known = match rhs {
                            CExpr::Sym(name) => !address_taken.contains(name)
                                && ssa.symbols.entries.get(name).is_some_and(|s| {
                                    matches!(s.kind, LocalKind::Scalar(t) if !matches!(t, CType::F32 | CType::F64 | CType::Void))
                                }),
                            CExpr::Int { .. } => true,
                            _ => false,
                        };
                        if known {
                            values.push(CellValue {
                                offset,
                                ty,
                                value: CExpr::cast(ty, rhs.clone()),
                            });
                        }
                    } else {
                        values.clear();
                    }
                }
                CStmt::Expr(expr) => replace_reads(expr, size, &values),
                CStmt::Lifecycle(_) => unreachable!(),
            }
        }
        if let Some(expr) = ssa.blocks[block].terminator.expr_mut() {
            if !unsafe_effect(expr) {
                replace_reads(expr, size, &values);
            }
        }
    }
}
