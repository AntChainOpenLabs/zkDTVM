require_passed_tests() {
    local log=$1 name
    shift
    grep -Eq '^running [1-9][0-9]* tests?$' "$log"
    for name in "$@"; do
        grep -Fxq "test $name ... ok" "$log"
    done
}
