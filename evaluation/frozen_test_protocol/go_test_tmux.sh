#!/bin/bash
# Run inside tmux session mri2ct_test: submit the one-time test job, wait for it, log everything.
P=/path/to/project/paper_v1; L=$P/work/go_test_tmux.log
cd $P/work
echo "GO TEST received; submitting $(date '+%F %T %z')" | tee -a $L
J=$(qsub ../scripts/test_once.pbs); echo "job $J" | tee -a $L
while qstat "$J" >/dev/null 2>&1; do sleep 60; done
echo "job left queue $(date '+%F %T %z')" | tee -a $L
cat $P/work/p1_TEST.o${J%%.*} 2>&1 | tee -a $L
cat $P/TEST_SCORED.txt 2>&1 | tee -a $L
echo "TMUX_WATCH_DONE" | tee -a $L
exec bash
