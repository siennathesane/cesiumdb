// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
use ra_ap_ide::NavigationTarget;
#[cfg(not(coverage))]
use ra_ap_ide::FilePosition;

/// Uses rust-analyzer's goto_implementation to find concrete impls of a trait method.
#[cfg(not(coverage))]
pub fn resolve_trait_impls(
    analysis: &ra_ap_ide::Analysis,
    config: &ra_ap_ide::GotoImplementationConfig,
    nav: &NavigationTarget,
) -> Vec<NavigationTarget> {
    let position = FilePosition {
        file_id: nav.file_id,
        offset: nav.focus_or_full_range().start(),
    };
    match analysis.goto_implementation(config, position) {
        Ok(Some(range_info)) => range_info.info,
        _ => Vec::new(),
    }
}

#[cfg(coverage)]
pub fn resolve_trait_impls(
    _analysis: &ra_ap_ide::Analysis,
    _config: &ra_ap_ide::GotoImplementationConfig,
    _nav: &NavigationTarget,
) -> Vec<NavigationTarget> {
    Vec::new()
}
