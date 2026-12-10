# The six training runs of this queue (sourced by lib.sh, submit_all.sh and job_smoke.sh).
#   tag             old v4 run   what it stands for
#   unet8_rec       R04          54M 8-level U-Net on the native 1 mm grid (v4 recipe: cosine LR + EMA, 80 epochs)
#   kunet_rec       R13          10.95M U-Net, same recipe: tests network size
#   unetpp_25d5     R16          UNet++ / ResNet-34 (BreizhCT family), 5 adjacent slices: the best single model of v4
#   unetpp_d1       R17          same, 1 slice: tests slices vs architecture
#   unetpp_25d5_bw  R18          R16 + bone weight 2: bone specialist (blend partner)
#   unetpp_25d5_s43 R19          R16 with seed 43: seed noise + second ensemble member
TAGS="unet8_rec kunet_rec unetpp_25d5 unetpp_d1 unetpp_25d5_bw unetpp_25d5_s43"
ENS="unetpp_25d5 unetpp_d1 unetpp_25d5_s43"      # ENS3 = mean of these three (each with flip TTA)
BW="unetpp_25d5_bw"                              # blend partner of ENS3 (alpha chosen on the validation patients)
short() {                                        # tag -> name used in results/scores/ and RESULTS.md
  case "$1" in
    unet8_rec) echo v4_unet8;; kunet_rec) echo v4_kunet;; unetpp_25d5) echo v4_unetpp5;; unetpp_d1) echo v4_unetpp1;;
    unetpp_25d5_bw) echo v4_unetpp5_bw;; unetpp_25d5_s43) echo v4_unetpp5_s43;; *) echo "v4_$1";;
  esac
}
