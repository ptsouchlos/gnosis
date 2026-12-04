profile := env('CARGO_PROFILE', 'dev')
bin := env('CARGO_BIN', '')
bin_flag := if bin != '' { '--bin ' + bin } else { '' }

# CARGO_LINKER picks a faster linker on Linux: default, mold or wild. wild needs GCC 16+, or Clang
# with an ld.wild on PATH. RUSTFLAGS from the environment is kept; it is only set when a linker is
# chosen, because an empty RUSTFLAGS would hide the rustflags in .cargo/config.toml.
linker := env('CARGO_LINKER', 'default')
_linker_flags := if linker == 'default' { '' } else if linker == 'mold' { '-C link-arg=-fuse-ld=mold' } else if linker == 'wild' { '-C link-arg=-fuse-ld=wild' } else { error('CARGO_LINKER must be default, mold or wild, got ' + linker) }
cargo := if _linker_flags == '' { 'cargo' } else { 'env "RUSTFLAGS=' + env('RUSTFLAGS', '') + ' ' + _linker_flags + '" cargo' }

[doc('Build the crate (CARGO_PROFILE selects the profile, default dev; CARGO_BIN a single binary)')]
[group('build')]
build *args:
    {{cargo}} build --profile {{profile}} {{bin_flag}} {{args}}

[doc('Build the crate with the release profile (CARGO_BIN selects a single binary)')]
[group('build')]
build-release *args:
    {{cargo}} build --release {{bin_flag}} {{args}}

[doc('Run a binary (CARGO_BIN selects it; pass cargo args before --, program args after)')]
[group('build')]
run *args:
    {{cargo}} run --profile {{profile}} {{bin_flag}} {{args}}

[doc('Run a binary with the release profile (CARGO_BIN selects it)')]
[group('build')]
run-release *args:
    {{cargo}} run --release {{bin_flag}} {{args}}

[doc('Run the tests')]
[group('test')]
test *args:
    {{cargo}} test {{args}}

[doc('Type-check without producing binaries')]
[group('build')]
check *args:
    {{cargo}} check --all-targets {{args}}

[doc('List the binaries of every workspace package as "package<TAB>binary" (needs jq)')]
[group('info')]
list-bins:
    cargo metadata --no-deps --format-version 1 | jq -r '.packages[] | .name as $p | .targets[] | select(.kind | index("bin")) | "\($p)\t\(.name)"'

[doc('List every target of every workspace package as "package<TAB>target<TAB>kinds" (needs jq)')]
[group('info')]
list-targets:
    cargo metadata --no-deps --format-version 1 | jq -r '.packages[] | .name as $p | .targets[] | "\($p)\t\(.name)\t\(.kind | join(","))"'

[doc('Remove the target directory')]
[group('build')]
clean:
    cargo clean
