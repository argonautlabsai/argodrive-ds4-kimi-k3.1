#!/bin/sh
# ergo_cuda_verify.sh MODEL_DIR TEST_DIR OUT_DIR [engine options]
#
# The CUDA engine against the tokens the Metal engine generated: for every NAME.prompt.ids in TEST_DIR with a
# NAME.expected-N.ids beside it, generates N tokens and compares them (the first position that differs is printed);
# plain1.prompt.ids ("The capital of France is") must continue " Paris.". Each run is made twice and must print the
# same hash of its streams. Where the tokens differ, the run is made again with the Metal engine's tokens followed,
# to show whether the other token was a near tie. The engine's output and log of every run stay in OUT_DIR. Ends
# with DONE and the count of failures; exit status 1 if anything failed.
#
#   sh tools/ergo/ergo_cuda_verify.sh /models/Ergo-mxfp4 cuda-test verify-1 --gpu 0
#   sh tools/ergo/ergo_cuda_verify.sh /models/Ergo-mxfp4 cuda-test verify-2 --gpu 0,1
if [ $# -lt 3 ]; then echo "usage: ergo_cuda_verify.sh MODEL_DIR TEST_DIR OUT_DIR [engine options]" >&2; exit 2; fi
M=$1; T=$2; O=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
ENGINE=${ERGO_ENGINE:-$HERE/../../ds4-ergo-cuda}
mkdir -p "$O" || exit 2
failed=0

# run NAME N TAG [options]: N tokens after NAME's prompt into OUT_DIR/NAME-N-TAG.ids and .log
run() {
    name=$1; n=$2; tag=$3; shift 3
    DS4_ERGO_QUIET=1 "$ENGINE" "$M" --ids "$(cat "$T/$name.prompt.ids")" --gen "$n" "$@" > "$O/$name-$n-$tag.ids" 2> "$O/$name-$n-$tag.log"
    status=$?
    if [ $status -ne 0 ]; then echo "FAILED  $name, $n tokens ($tag): the engine ended with status $status; see $O/$name-$n-$tag.log"; failed=$((failed + 1)); fi
    grep "pass 1: prompt" "$O/$name-$n-$tag.log" | sed "s/^ds4-ergo: /        $name $n $tag: /"
}
hash_of() { sed -n 's/.*pass 1: .*streams \([0-9a-f]*\).*/\1/p' "$1"; }

for expected in "$T"/*.expected-*.ids; do
    [ -f "$expected" ] || continue
    name=$(basename "$expected" | sed 's/\.expected-.*//')
    n=$(basename "$expected" .ids | sed 's/.*\.expected-//')
    run "$name" "$n" a "$@"
    if python3 - "$expected" "$O/$name-$n-a.ids" "$name, $n tokens" <<'EOF'
import sys
want = [int(x) for x in open(sys.argv[1]).read().replace(",", " ").split()]
got = [int(x) for x in open(sys.argv[2]).read().replace(",", " ").split()]
same = 0
while same < min(len(want), len(got)) and want[same] == got[same]:
    same += 1
if same == len(want) == len(got):
    print("ok      %s: the %d tokens of the Metal engine" % (sys.argv[3], same))
    sys.exit(0)
print("FAILED  %s: %d tokens equal, then at generated token %d (counted from 0) the Metal engine has %s and this engine %s; %d and %d tokens in all"
      % (sys.argv[3], same, same, want[same] if same < len(want) else "nothing", got[same] if same < len(got) else "nothing", len(want), len(got)))
sys.exit(1)
EOF
    then :; else
        failed=$((failed + 1))
        # Two engines that add in a different order differ by a rounding step now and then, and a token whose two
        # best sums are close can then fall the other way. The same run again with the Metal engine's tokens
        # followed (--follow) says, for every position where this engine would choose another token, how far the
        # Metal engine's token is behind in this engine's sums, and how many of the other positions agree.
        case " $* " in
            *" --draft "*) ;;
            *)  DS4_ERGO_QUIET=1 "$ENGINE" "$M" --ids "$(cat "$T/$name.prompt.ids")" --gen "$n" --follow "$expected" "$@" > "$O/$name-$n-follow.ids" 2> "$O/$name-$n-follow.log"
                grep -E "generated token|followed" "$O/$name-$n-follow.log" | sed "s/^ds4-ergo: pass 1: /        /" ;;
        esac
    fi
    if [ "$n" -le 64 ]; then                                # the second run, for the hash, on the short ones
        run "$name" "$n" b "$@"
        ha=$(hash_of "$O/$name-$n-a.log"); hb=$(hash_of "$O/$name-$n-b.log")
        if [ -n "$ha" ] && [ "$ha" = "$hb" ] && cmp -s "$O/$name-$n-a.ids" "$O/$name-$n-b.ids"; then echo "ok      $name, $n tokens: two runs, the same tokens and the same streams $ha"
        else echo "FAILED  $name, $n tokens: two runs gave streams '$ha' and '$hb'"; failed=$((failed + 1)); fi
    fi
done

if [ -f "$T/plain1.prompt.ids" ]; then
    run plain1 3 a "$@"
    text=$(python3 "$HERE/ergo_tok.py" "$M" decode "$(cat "$O/plain1-3-a.ids")")
    case "$text" in
        " Paris."*) echo "ok      plain1: \"The capital of France is\" continues \"$text\" (ids $(cat "$O/plain1-3-a.ids"))" ;;
        *) echo "FAILED  plain1: \"The capital of France is\" continues \"$text\" (ids $(cat "$O/plain1-3-a.ids")), not \" Paris.\""; failed=$((failed + 1)) ;;
    esac
fi
echo "DONE: $failed failed"
[ "$failed" -eq 0 ]
