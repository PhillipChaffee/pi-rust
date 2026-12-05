#!/usr/bin/env bash
# Runs every PR-blocking gate from this folder's README, in parallel.
# Keep this gate list in sync with the CI steps in ci.yml. Mutation
# testing is nightly only, so it is deliberately not here.
#
# Fast path: passing gate names runs just those gates
# (`./run-gates.sh tests` skips the instrumented coverage rebuild for
# everyday loops); no arguments keeps the full battery.
#
# The gate commands below are opaque strings that run_gates.sh evaluates
# at runtime; shellcheck sees them out of context here.
# shellcheck disable=SC2016,SC2027,SC2086,SC2154

set -u -o pipefail

log_dir="$(mktemp -d)"
trap 'rm -rf "$log_dir"' EXIT

names=()
cmds=()
add() {
	names+=("$1")
	cmds+=("$2")
}
add "format" "cargo fmt --all -- --check"
add "lint" "cargo clippy --workspace --all-targets -- -D warnings"
add "doc" "RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps"
# The gate mirrors the CI test carriers: nextest runs the suite (libtest's
# threaded harness races process-global tests that nextest's one process
# per test never sees — measured twice on this gate's content), and the doc
# step carries the doctests nextest does not run. --no-fail-fast: one
# failure must not strand the remaining suites un-run; the gate fails anyway.
add "tests" "cargo nextest run --workspace --no-fail-fast && cargo test --doc --workspace"
# The functions metric counts compiler-emitted instances, not source
# functions: async-fn wrappers and cross-CGU inlined copies land in the
# denominator with counters no test can reach (the call sites use the
# inlined copy), so a percentage decays with every async-heavy module
# however well tested — main's own margin was 0.12% before #124. The
# absolute budget keeps the machine-enforced bound (every genuinely
# untested function raises the count) without charging for compiler
# plumbing; ratchet it down as the measured count shrinks and revisit
# when upstream ships instance dedup (taiki-e/cargo-llvm-cov#512,
# rust-lang/rust#84605). Measured 718 uncovered on the #124 merge tree on macOS against 620 at its original base; the Linux runners measure higher (platform-conditional code turns into never-executed instances), so the budget leaves that cross-platform delta headroom.
# #131, Linux CI run 47455465183: lines 162,018/170,528 (95.01%),
# regions 226,173/240,436 (94.07%), 1,058 uncovered functions.
# Both percentage floors pass; the same headroom rule gives
# 1,058 + 62 = 1,120 for the interactive frame's emitted instances.
add "coverage" "cargo llvm-cov nextest --workspace --no-fail-fast --ignore-filename-regex '(^|/)tests\.rs$' --fail-under-lines 95 --fail-under-regions 94 --fail-uncovered-functions 1120 --lcov --output-path lcov.info"

add "spell-check" "typos"
add "markdown-lint" "markdownlint-cli2 \"**/*.md\""
add "link-check" "lychee --no-progress ."
add "secret-scan" "gitleaks detect --no-git --redact"
add "duplication" "jscpd"
add "advisories" "osv-scanner scan -r ."
# CDLA-Permissive-2.0: webpki-roots ships Mozilla's root store data under it.
# Zlib: the compression stacks reqwest pulls (zlib-rs) ship under it.
# BSL-1.0: arboard's Windows backend alone (clipboard-win, error-code); the
# map's Windows exclusion keeps it uncompiled on every gate platform.
add "license-check" "osv-scanner scan -r . --licenses=MIT,Apache-2.0,ISC,BSD-3-Clause,BSD-2-Clause,MPL-2.0,PSF-2.0,Unicode-3.0,Python-2.0,Unlicense,CC0-1.0,0BSD,Apache-1.1,BSD-3-Clause-Clear,LGPL-3.0-only,BlueOak-1.0.0,CC-BY-3.0,CDLA-Permissive-2.0,Zlib,BSL-1.0"
add "deny-advisories" "cargo deny check advisories"
add "deny-licenses" "cargo deny check licenses"
add "deny-bans" "cargo deny check bans"
add "unused-deps" "cargo shear --deny-warnings"
add "todo-policy" 'rc=0; git grep --untracked --no-recurse-submodules -nE "TODO|FIXME" -- "*.rs" || rc=$?; test "$rc" -eq 1'
add "shell-lint" 'for sh in $(git ls-files "*.sh"); do shellcheck "$sh"; done'
add "shell-format" 'for sh in $(git ls-files "*.sh"); do shfmt -d "$sh"; done'
add "workflow-yaml-lint" "yamllint ./.github/workflows/*.yml $(find . -mindepth 2 -maxdepth 2 \( -name 'ci.yml' -o -name 'mutation.yml' \) -not -path './.github/*' | tr '\n' ' ')"
add "workflow-lint" "actionlint ./.github/workflows/*.yml $(find . -mindepth 2 -maxdepth 2 \( -name 'ci.yml' -o -name 'mutation.yml' \) -not -path './.github/*' | tr '\n' ' ')"
if [ "$#" -gt 0 ]; then
	for want in "$@"; do
		known=0
		for name in "${names[@]}"; do
			[ "$want" = "$name" ] && known=1
		done
		if [ "$known" -eq 0 ]; then
			echo "unknown gate: $want"
			echo "known gates: ${names[*]}"
			exit 2
		fi
	done
fi
for i in "${!names[@]}"; do
	name="${names[$i]}"
	selected=1
	if [ "$#" -gt 0 ]; then
		selected=0
		for want in "$@"; do
			[ "$want" = "$name" ] && selected=1
		done
	fi
	if [ "$selected" -eq 0 ]; then
		continue
	fi
	cmd="${cmds[$i]}"
	(
		if eval "$cmd" >"$log_dir/$name.log" 2>&1; then
			echo "PASS  $name" >"$log_dir/$name.status"
		else
			echo "FAIL  $name" >"$log_dir/$name.status"
			printf '%s\n' "--- $name output ---" >>"$log_dir/failures.log"
			cat "$log_dir/$name.log" >>"$log_dir/failures.log"
		fi
	) &
done
wait

cat "$log_dir"/*.status 2>/dev/null
if [ -f "$log_dir/failures.log" ]; then
	echo "=== failing gate output ==="
	cat "$log_dir/failures.log"
	exit 1
fi
echo "all gates pass"
