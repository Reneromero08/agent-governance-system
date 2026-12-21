# Which changes to a route leave its destination unchanged?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B route.py --verify
Research-Gate: diagnostic path equality and geometric prediction, no optimization

Follow [011](MARK.md). OFF-FRAME for a complexity crossing. This
calibration resolves endpoint equalities. No delegation or fitting.

1. One mobile observer follows ports 0,1, drops one marker and stays
   there for the entire survey. The ports are involutions. For any
   two short words u,v insert u followed by reverse(v) at the end
   of that route, read the marker and undo the insertion. Test every
   unordered pair of reduced words through length 5, including empty.
   Record exact ball sizes without a map. Also test the smaller
   intervention of swapping adjacent two-step blocks. Count the
   whole survey and a simpler representative scan on the same data.
   Compare with recognizing home instead. Include readout, program
   and data storage, travel, retrieval and computation.
2. Give the decoder only port count, words and binary comparisons.
   Fit a candidate flat description using all comparisons through
   length 3. A word's candidate displacement is the alternating sum
   of its port unit vectors. Keep parity. Factor out the rational
   span of observed differences at equal endpoints with equal parity.
   Candidate dimension is port count minus one minus relation rank.
   This is a supplied hypothesis about motion, never a supplied rank
   or assigned layout. Reject if parity fails, any comparison differs,
   or predicted ball sizes differ at radii 4 and 5. Report false
   positives and negatives on all held-out pairs. Compare with simply
   predicting that distinct reduced words always differ.
3. Use all 12 anonymous networks and all three periodic controls from
   011. As new calibrations use five ports acting between two layers
   by shifts (0,e1,e2,-e1,-e2), (0,e1,e2,e3,e1+e2) and (0,e1,e2,e3,e4)
   on periods 17. These controls supply dimensions only to the
   generator. Switch colors 0 and 1 along one complete two-color
   component through the marker in the new cubic control and check
   the same physical neighborhood. Test relabeling and disabled sensing.
4. To test transfer, for each network take 16 separately generated
   nonbacktracking contexts of length 12 from that same fixed marker.
   Insert each pair of distinct reduced three-step words as above,
   undoing the context before reading. Seed 282120 in panel order.
   Require zero prediction errors there too. Check ball sizes by an
   independent graph search, plus growth at radii 4,8,16,32 on the
   anonymous networks. Require both late doublings within 0.25 of
   three before suggesting sustained cubic growth on an anonymous
   network. Seek an exact counterexample even to perfect local data.
   Stop after this panel. No assertion of infinite dimension from
   a finite pass.
