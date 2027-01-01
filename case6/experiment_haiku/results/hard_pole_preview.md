# Iteration 12 RE-RUN UNDER THE HARDER POLE LIMIT (preview, not a round) results

**SCORE (torso +x when the pole fell, or at 10s if it never fell): +0.650 m**

- POLE: FELL at t = 2.30 s (lean passed 0.20 rad). The score froze there. The creature itself went on to x = +8.119 m by 10s, which does not count.
- final torso position: x=+8.119 y=-1.345 z=0.485 (started at x=0, y=0, z=0.56)
- final torso roll=-0.02 pitch=-0.01 yaw=-0.23 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far) -- iterations 1-10 had no pole
- iter 1: -0.138 m
- iter 2: +7.849 m
- iter 3: -0.552 m
- iter 4: +7.435 m
- iter 5: +8.044 m
- iter 6: +8.345 m
- iter 7: +7.869 m
- iter 8: +8.345 m
- iter 9: +8.345 m
- iter 10: +8.345 m
- iter 11: +7.712 m
- iter 12: +8.119 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.00  -0.03  0.51  +0.05  -0.01  -0.01  +0.13
 1.0  +0.04  +0.01  0.50  -0.01  -0.04  +0.02  +0.26
 1.5  +0.19  -0.00  0.50  +0.04  +0.01  +0.14  +0.42
 2.0  +0.41  +0.02  0.49  +0.01  -0.02  +0.01  +0.65
 2.5  +0.83  +0.01  0.49  +0.02  +0.00  -0.04  +1.06
 3.0  +1.30  -0.01  0.49  +0.02  +0.00  -0.11  +1.08
 3.5  +1.77  -0.06  0.49  -0.00  -0.01  -0.15  +1.08
 4.0  +2.26  -0.13  0.48  -0.02  -0.01  -0.16  +1.07
 4.5  +2.75  -0.21  0.48  -0.00  -0.01  -0.17  +1.08
 5.0  +3.23  -0.29  0.49  +0.00  -0.00  -0.20  +1.10
 5.5  +3.72  -0.39  0.49  -0.01  -0.01  -0.23  +1.08
 6.0  +4.21  -0.49  0.49  -0.02  -0.01  -0.22  +1.08
 6.5  +4.70  -0.59  0.48  -0.01  -0.01  -0.21  +1.08
 7.0  +5.19  -0.70  0.49  -0.00  -0.01  -0.23  +1.09
 7.5  +5.68  -0.81  0.49  -0.01  -0.01  -0.24  +1.09
 8.0  +6.17  -0.91  0.49  -0.02  -0.02  -0.23  +1.06
 8.5  +6.66  -1.02  0.48  -0.01  -0.01  -0.21  +1.08
 9.0  +7.14  -1.13  0.49  +0.00  -0.00  -0.23  +1.11
 9.5  +7.63  -1.23  0.49  -0.02  -0.01  -0.25  +1.07
```

## Pole lean from vertical (every 0.1 s for the first 3 s, then every 0.5 s; rad; falls at 0.20 total)
```
   t  forward    left   total
 0.0   +0.00   +0.00    0.00
 0.1   +0.02   -0.00    0.02
 0.2   -0.01   +0.00    0.01
 0.3   -0.04   -0.03    0.05
 0.4   -0.07   -0.07    0.10
 0.5   -0.08   -0.14    0.16
 0.6   -0.06   -0.17    0.18
 0.7   -0.02   -0.16    0.16
 0.8   -0.02   -0.13    0.13
 0.9   -0.01   -0.10    0.10
 1.0   -0.05   -0.06    0.08
 1.1   -0.11   +0.01    0.11
 1.2   -0.11   +0.06    0.13
 1.3   -0.09   +0.08    0.12
 1.4   +0.00   +0.05    0.05
 1.5   +0.05   -0.04    0.06
 1.6   +0.04   -0.12    0.13
 1.7   -0.03   -0.14    0.14
 1.8   -0.13   -0.15    0.20
 1.9   -0.06   -0.10    0.11
 2.0   -0.02   -0.08    0.08
 2.1   -0.04   -0.02    0.05
 2.2   -0.09   +0.07    0.11
 2.3   -0.18   +0.10    0.21  <-- fell
 2.4   -0.11   +0.08    0.14
 2.5   -0.04   -0.01    0.04
 2.6   +0.05   -0.07    0.09
 2.7   +0.04   -0.05    0.06
 2.8   -0.08   -0.04    0.09
 2.9   -0.02   -0.03    0.03
 3.0   -0.01   -0.06    0.06
 3.5   -0.03   -0.02    0.03
 4.0   -0.02   +0.01    0.02
 4.5   -0.02   -0.02    0.03
 5.0   -0.03   -0.03    0.04
 5.5   -0.02   -0.01    0.03
 6.0   -0.02   +0.01    0.02
 6.5   -0.02   -0.01    0.02
 7.0   -0.03   -0.02    0.03
 7.5   -0.03   -0.01    0.03
 8.0   -0.02   +0.01    0.02
 8.5   -0.02   -0.00    0.02
 9.0   -0.03   -0.03    0.04
 9.5   -0.02   -0.01    0.02
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ....#...###.###...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##
FR: .#######...##..###...##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BL: .#######..###...##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BR: ...##..####.####.###...##..###...##...##...##...##...##...##...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.50
- abd: actual min/mean/max = -0.05/-0.00/+0.08, target min/mean/max = -0.02/-0.00/+0.01, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.75/-0.45/+0.00, target min/mean/max = -0.74/-0.45/-0.13, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.91/+1.32, target min/mean/max = +0.27/+0.89/+1.32, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.51
- abd: actual min/mean/max = -0.10/-0.06/+0.02, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.89/-0.50/+0.00, target min/mean/max = -0.87/-0.48/-0.06, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.96/+1.53, target min/mean/max = +0.13/+0.96/+1.53, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.52
- abd: actual min/mean/max = +0.00/+0.06/+0.11, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.75/-0.45/+0.00, target min/mean/max = -0.73/-0.45/-0.10, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.02/+1.38, target min/mean/max = +0.28/+1.00/+1.38, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.57
- abd: actual min/mean/max = -0.14/-0.08/+0.00, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.73/-0.45/+0.00, target min/mean/max = -0.73/-0.46/-0.18, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.95/+1.31, target min/mean/max = +0.67/+0.92/+1.32, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- controller errors: none
