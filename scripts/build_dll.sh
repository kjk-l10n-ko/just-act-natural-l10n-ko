#!/usr/bin/env bash
# Assembly-CSharp.dll + {english: korean} map -> patched dll, with Mono.Cecil in the .NET SDK container.
# usage: scripts/build_dll.sh <in.dll> <map.json> <out.dll> [titles.json]   (paths absolute or repo-relative; titles.json must sit next to map.json)
set -euo pipefail
S="$(cd "$(dirname "$0")/.." && pwd)"; cd "$S"
IN="$(realpath "$1")"; MAP="$(realpath "$2")"; OUT="$(realpath -m "$3")"; TITLES="${4:+$(realpath "$4")}"
mkdir -p "$(dirname "$OUT")"
exec docker run --rm -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -e HOME=/tmp -e DOTNET_CLI_HOME=/tmp/dotnet-home \
  -e DOTNET_CLI_TELEMETRY_OPTOUT=1 -e DOTNET_NOLOGO=1 -e NUGET_PACKAGES=/nuget \
  -v "$S:/work" -v "jan-dllpatch-nuget:/nuget" -v "$(dirname "$IN"):/in:ro" -v "$(dirname "$MAP"):/map:ro" -v "$(dirname "$OUT"):/out" -w /work \
  mcr.microsoft.com/dotnet/sdk:8.0 bash -c '
    set -e
    dotnet build scripts/dllpatch/dllpatch.csproj -c Release -p:BaseIntermediateOutputPath=/tmp/obj/ -o /tmp/bin --nologo -v q >/dev/null
    dotnet /tmp/bin/dllpatch.dll --dll "/in/$1" --map "/map/$2" --out "/out/$3" ${4:+--titles "/map/$4"}
    chown "$HOST_UID:$HOST_GID" "/out/$3"
  ' _ "$(basename "$IN")" "$(basename "$MAP")" "$(basename "$OUT")" "${TITLES:+$(basename "$TITLES")}"
