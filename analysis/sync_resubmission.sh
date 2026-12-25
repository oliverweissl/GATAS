#!/bin/sh
# Copy the tables and figures of the resubmission (untargeted GATAS only) into the paper repo ../../Gatas_paper
# (run the notebooks first: RQ0_Ablation, RQ1_Effectiveness, RQ2_Efficiency, RQ3_Validity, RQ4_Failures)
cd "$(dirname "$0")" || exit 1
P=../../Gatas_paper
cp _tables/rq1_asr.tex $P/tables/rq1.tex
cp _tables/rq2_asr.tex $P/tables/rq2.tex
cp _tables/rq3_asr_absolute.tex $P/tables/rq3.tex
cp _tables/rq4_failures.tex $P/tables/rq4.tex
[ -f _tables/rq0_cmaes.tex ] && cp _tables/rq0_cmaes.tex $P/tables/rq0.tex
cp _figures/tradeoff_asr.pdf _figures/spec_asr_013.jpg $P/data/figs/
