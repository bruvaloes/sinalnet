#!/bin/sh
# Junta a gravacao do celular da vitima e a do console do atacante num video so,
# lado a lado, para tocar os dois ao mesmo tempo na apresentacao.
#
# Uso:
#   ./juntar_videos.sh videos/vitima.mp4 videos/atacante.mp4 [atraso_vitima_s]
#
# atraso_vitima_s (opcional): quantos segundos cortar do inicio do video da
# vitima para sincronizar com o do atacante. Use o relogio que aparece no canto
# da camera interceptada no console para achar o mesmo instante nos dois videos.
# Se o video do atacante comecar depois, passe um numero negativo.
#
# Saida: videos/demo_lado_a_lado.mp4 (o slide "Demonstracao" aponta para ele).

set -e
vitima="$1"
atacante="$2"
atraso="${3:-0}"
saida="videos/demo_lado_a_lado.mp4"

if [ -z "$vitima" ] || [ -z "$atacante" ]; then
  echo "uso: $0 video_vitima video_atacante [atraso_vitima_s]" >&2
  exit 1
fi
mkdir -p videos

corte_vitima=""
corte_atacante=""
case "$atraso" in
  -*) corte_atacante="-ss ${atraso#-}" ;;
  0) ;;
  *) corte_vitima="-ss $atraso" ;;
esac

# os dois na mesma altura (1080), lado a lado, sem audio; para no fim do mais curto
ffmpeg -y $corte_vitima -i "$vitima" $corte_atacante -i "$atacante" \
  -filter_complex "[0:v]scale=-2:1080,setsar=1[v];[1:v]scale=-2:1080,setsar=1[a];[v][a]hstack=inputs=2:shortest=1,pad=ceil(iw/2)*2:ceil(ih/2)*2[out]" \
  -map "[out]" -an -c:v libx264 -pix_fmt yuv420p -crf 20 -preset medium "$saida"

echo "video salvo em $saida"
