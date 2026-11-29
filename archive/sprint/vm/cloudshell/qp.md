qp8.sh (extra v6e-8 "tpu-v6e-8p"): patch, q11 header, swap FP8->BF16 checkpoint, RB w8-bf16-tp8, w8-bf16-tp8-ep, w8-bf16-tp8-ep-mtp2, PDONE.
qp4.sh (extra v6e-4 "tpu-v6e-4p"): patch, q10 header, w4-tp4-ep-mtp2-kvbf16, -gmu07, -mbt8k (reverse of the main order), PDONE.
Started 2026-11-28 14:59 KST: nohup bash ~/par.sh tpu-v6e-8p v6e-8 ~/qp8.sh tpu-v6e-8s ~/z8 ~/pullp8 ; nohup bash ~/par.sh tpu-v6e-4p v6e-4 ~/qp4.sh tpu-v6e-4 ~/vm_zone ~/pullp4
