# Run ". ./shared/env.sh" from 02_advanced_research, or set G10_LAB in a launcher.
G10_LAB="${G10_LAB:-$PWD}"
if [ ! -f "$G10_LAB/shared/env.sh" ]; then
    echo "請從 02_advanced_research 目錄載入 shared/env.sh" >&2
    return 1
fi
for g10_dir in "$G10_LAB"/0[1-6]_*/* "$G10_LAB/shared" "$G10_LAB/local/deps"; do
    [ -d "$g10_dir" ] || continue
    case "${g10_dir##*/}" in
        models|features|analysis|evaluation|scripts|builders|shared|deps) ;;
        *) continue ;;
    esac
    case ":${PYTHONPATH:-}:" in
        *":$g10_dir:"*) ;;
        *) export PYTHONPATH="$g10_dir${PYTHONPATH:+:$PYTHONPATH}" ;;
    esac
done
unset g10_dir
