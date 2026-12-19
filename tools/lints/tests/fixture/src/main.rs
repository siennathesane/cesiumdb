#![allow(dead_code)]

// House-style logging shims: the fixture has no external dependencies, and
// unlogged_error_returns matches by macro NAME through expansion, so these
// exercise exactly the detection path used for `tracing::error!` /
// `log::error!` without pulling in a facade.
macro_rules! error {
    ($($arg:tt)*) => {{
        let _ = format!($($arg)*);
    }};
}
macro_rules! warn {
    ($($arg:tt)*) => {{
        let _ = format!($($arg)*);
    }};
}

// CLEAN: top of the file — the only sanctioned import position
use std::fmt::Display;

use house::Ordering;

mod generated;

mod house {
    #[derive(Clone, Copy)]
    pub enum Ordering {
        Relaxed,
        Acquire,
    }
}

pub struct Marker {
    pub id: u8,
}

// Two house lints are exercised here, and tests/verify.sh diffs the driver
// output against EXPECTED.out:
//   * or_default_methods — every `*_or_default`-suffixed method, at call
//     sites and definitions (EXPECT-or-default markers)
//   * fallback_methods — the enumerated Option/Result combinator ban
//     (EXPECT-fallback markers)
// CLEAN sites must stay silent.

trait Store {
    fn fetch(&self) -> u32;

    // EXPECT-or-default: trait method with a default body
    fn fetch_or_default(&self) -> u32 {
        0
    }
}

trait RawStore {
    // EXPECT-or-default: required trait method (no body)
    fn load_or_default(&self) -> u32;
}

struct Config;

impl Config {
    // EXPECT-or-default: associated function definition
    fn new_or_default() -> Self {
        Config
    }
}

// EXPECT-or-default: free function definition
fn load_or_default() -> u32 {
    7
}

// EXPECT-unlogged: tail Err fabricated without a preceding error log
fn err_y() -> Result<u32, String> {
    Err("e".to_string())
}

// EXPECT-unlogged: `return Err` with no log in the if-block
fn err_if_block(bad: bool) -> Result<u32, String> {
    if bad {
        return Err("bad".to_string());
    }
    Ok(1)
}

// CLEAN: the log immediately precedes the return, same block
fn err_logged_return(bad: bool) -> Result<u32, String> {
    if bad {
        error!("bad configuration");
        return Err("bad".to_string());
    }
    Ok(1)
}

// EXPECT-unlogged: `warn!` is not the sanctioned level
fn err_wrong_level(bad: bool) -> Result<u32, String> {
    if bad {
        warn!("bad configuration");
        return Err("bad".to_string());
    }
    Ok(1)
}

// CLEAN: log in the same arm block as the tail Err
fn err_arm_logged(which: u8) -> Result<u32, String> {
    match which {
        0 => Ok(0),
        _ => {
            error!("unknown selector {which}");
            Err("bad".to_string())
        }
    }
}

// EXPECT-unlogged: bare arm Err — no block, no log
fn err_bare_arm(which: u8) -> Result<u32, String> {
    match which {
        0 => Ok(0),
        _ => Err("unknown selector".to_string()),
    }
}

// CLEAN: the log is woven into the Err argument itself
fn err_arg_logged(bad: bool) -> Result<u32, String> {
    if bad {
        return Err({
            error!("bad configuration");
            "bad".to_string()
        });
    }
    Ok(1)
}

// EXPECT-unlogged: the log runs in a sibling block, not on the return path
fn err_other_branch(bad: bool) -> Result<u32, String> {
    if !bad {
        error!("healthy path");
    }
    if bad {
        return Err("bad".to_string());
    }
    Ok(1)
}

// EXPECT-unlogged: let-else fabricates and returns an Err, no log
fn err_let_else(opt: Option<u32>) -> Result<u32, String> {
    let Some(v) = opt else {
        return Err("missing value".to_string());
    };
    Ok(v)
}

// CLEAN: let-else with the log before the return
fn err_let_else_logged(opt: Option<u32>) -> Result<u32, String> {
    let Some(v) = opt else {
        error!("missing value");
        return Err("missing value".to_string());
    };
    Ok(v)
}

// CLEAN: `?` propagation bubbles an existing error; only Err *construction*
// is checked
fn err_propagates(opt: Option<u32>) -> Result<u32, String> {
    let v = err_let_else_logged(opt)?;
    Ok(v + 1)
}

// CLEAN: house methods named like banned combinators — the fallback lint
// resolves receivers to the std types, so these must stay silent
struct House;

impl House {
    fn ok(&self) -> u32 {
        1
    }
    fn or(&self, other: u32) -> u32 {
        other
    }
}

fn main() {
    let x: Option<u32> = None;

    // EXPECT-or-default: Option method call
    let _ = x.unwrap_or_default();
    // EXPECT-or-default: Result method call
    let _ = err_y().unwrap_or_default();
    // EXPECT-or-default: free function call
    let _ = load_or_default();
    // EXPECT-or-default: associated function call
    let _ = Config::new_or_default();
    // EXPECT-or-default: UFCS path call
    let _ = <Option<u32>>::unwrap_or_default(None);

    // EXPECT-fallback: hidden value fallback
    let _ = x.unwrap_or(0);
    // EXPECT-fallback: hidden closure fallback
    let _ = x.unwrap_or_else(|| 0);
    // EXPECT-fallback: value fallback, lazy sibling
    let _ = x.or(Some(1));
    // EXPECT-fallback: closure fallback, lazy sibling
    let _ = x.or_else(|| Some(1));
    // EXPECT-fallback: None branch hides in an argument
    let _ = x.map_or(0, |v| v + 1);
    // EXPECT-fallback: None branch hides in a closure
    let _ = x.map_or_else(|| 0, |v| v + 1);
    // EXPECT-fallback: hidden insertion of a fallback value
    let mut opt = x;
    let _ = opt.get_or_insert(0);
    // EXPECT-fallback: hidden insertion from a closure
    let _ = opt.get_or_insert_with(|| 0);
    // EXPECT-fallback: hidden insertion of a silent default
    let _ = opt.get_or_insert_default();

    // EXPECT-fallback: hidden value fallback
    let _ = err_y().unwrap_or(0);
    // EXPECT-fallback: hidden closure fallback
    let _ = err_y().unwrap_or_else(|_| 0);
    // EXPECT-fallback: value fallback, lazy sibling
    let _ = err_y().or::<String>(Ok(1));
    // EXPECT-fallback: closure fallback, lazy sibling
    let _ = err_y().or_else(|_| Ok::<_, String>(1));
    // EXPECT-fallback: closure fallback with a plain binding (autofixable)
    let _ = err_y().or_else(|e| Err(e.to_string()));
    // EXPECT-fallback: Err branch hides in an argument
    let _ = err_y().map_or(0, |v| v);
    // EXPECT-fallback: Err branch hides in a closure
    let _ = err_y().map_or_else(|_| 0, |v| v);
    // EXPECT-fallback: Err silently discarded
    let _ = err_y().ok();
    // EXPECT-fallback: UFCS path call
    let _ = <Option<u32>>::unwrap_or(None, 0);

    // CLEAN: house `ok`/`or` methods, not std's
    let h = House;
    let _ = h.ok();
    let _ = h.or(2);

    // CLEAN: the error-fabricating direction is the good direction
    let _ = x.ok_or("no value");
    let _ = x.ok_or_else(|| "no value");

    // CLEAN: predicates and views hide no branch
    let _ = x.is_some_and(|v| v > 0);
    let _ = x.is_none_or(|v| v > 0);
    let _ = err_y().as_ref();
    let _ = err_y().map_err(|e| e.len());
    let _ = x.inspect(|v| {
        let _ = v;
    });

    // CLEAN: explicit branches — the sanctioned form
    let _ = match x {
        Some(v) => v,
        None => 0,
    };
    let _ = match err_y() {
        Ok(v) => v,
        Err(_) => 0,
    };
    let v = if let Some(v) = x { v } else { 0 };
    let _ = v;

    // EXPECT-module-paths: module layer inline (std)
    std::mem::drop(String::new());
    // EXPECT-module-paths: module layer inline in a turbofish call
    let _ = std::mem::size_of::<u8>();
    // EXPECT-module-paths: module layer inline (house module)
    let _ = house::Ordering::Relaxed;
    // EXPECT-module-paths: module layer in a pattern
    let ord = Ordering::Relaxed;
    let _ = match ord {
        house::Ordering::Relaxed => 0,
        _ => 1,
    };
    // EXPECT-module-paths: module layer in a struct literal
    let _ = crate::Marker { id: 0 };

    // CLEAN: the imported item starts the path — exactly one layer
    let _ = Ordering::Relaxed;
    let _ = match ord {
        Ordering::Relaxed => 0,
        _ => 1,
    };
}

// EXPECT-module-paths: module layer in a type
fn takes_marker(m: crate::Marker) -> u8 {
    m.id
}

// CLEAN: a Display bound at the top-level import's consumer
fn display_bound<T: Display>(t: T) -> String {
    format!("{t}")
}

// CLEAN: a nested inline module's own top-level imports are fine
mod inner {
    use std::fmt::Display;

    pub fn render<T: Display>(t: T) -> String {
        format!("{t}")
    }
}

// EXPECT-nested-imports: last-mile import at the point of use
fn nested_use() -> usize {
    use std::collections::HashMap;

    let map: HashMap<u32, u32> = HashMap::new();
    map.len()
}

// EXPECT-nested-imports: last-mile import in an inline module — the fix
// hoists to the module's own top, not the crate's
mod hoist_target {
    pub fn count() -> usize {
        use std::collections::HashSet;

        let set: HashSet<u32> = HashSet::new();
        set.len()
    }
}

// CLEAN: plain single-super import at the top of a child module
mod child {
    use super::Marker;

    pub fn _m() -> Marker {
        Marker { id: 0 }
    }

    // CLEAN: a cfg(test)-gated glob is compiled only under test
    #[cfg(test)]
    use super::*;
}

// EXPECT-super-imports: parent glob outside a test module
mod notest {
    use super::*;

    pub fn _f() -> u8 {
        let _ = Ordering::Relaxed;
        1
    }
}

// CLEAN: the house-idiom test module — `use super::*;` is exactly for these
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke() {
        assert_eq!(nested_use(), 0);
    }
}

// EXPECT-super-imports: climbing two levels is never allowed
mod outer2 {
    mod inner2 {
        use super::super::Marker;

        pub fn _m() -> Marker {
            Marker { id: 0 }
        }
    }
}
