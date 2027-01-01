# Iteration 10 RE-RUN WITH THE POLE (preview, not a round) results

**SCORE (torso +x when the pole fell, or at 10s if it never fell): +0.254 m**

- POLE: FELL at t = 0.88 s (lean passed 0.38 rad). The score froze there. The creature itself went on to x = +8.484 m by 10s, which does not count.
- final torso position: x=+8.484 y=-0.590 z=0.485 (started at x=0, y=0, z=0.56)
- final torso roll=+0.00 pitch=-0.01 yaw=-0.21 rad; upside down: False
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

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.04  +0.05  0.50  -0.12  -0.07  -0.03  +0.50
 1.0  +0.28  +0.11  0.49  -0.09  +0.05  +0.28  +0.33
 1.5  +0.63  +0.08  0.49  +0.15  +0.10  +0.27  +1.07
 2.0  +0.93  +0.11  0.50  +0.08  +0.08  +0.11  +0.91
 2.5  +1.31  +0.18  0.50  -0.04  -0.00  +0.03  +1.04
 3.0  +1.77  +0.23  0.49  -0.08  -0.00  +0.05  +0.87
 3.5  +2.23  +0.24  0.49  +0.02  +0.03  +0.09  +1.07
 4.0  +2.66  +0.26  0.49  +0.02  +0.01  -0.03  +1.05
 4.5  +3.13  +0.25  0.49  -0.02  -0.02  -0.07  +1.05
 5.0  +3.62  +0.23  0.48  -0.01  -0.01  -0.06  +1.04
 5.5  +4.10  +0.19  0.48  +0.02  +0.00  -0.09  +1.10
 6.0  +4.57  +0.14  0.49  +0.01  -0.00  -0.16  +1.07
 6.5  +5.05  +0.07  0.49  -0.01  -0.01  -0.18  +1.08
 7.0  +5.54  -0.01  0.49  -0.02  -0.01  -0.18  +1.08
 7.5  +6.04  -0.10  0.48  -0.01  -0.01  -0.18  +1.08
 8.0  +6.52  -0.19  0.49  -0.00  -0.01  -0.20  +1.09
 8.5  +7.01  -0.28  0.49  -0.00  -0.01  -0.22  +1.10
 9.0  +7.50  -0.38  0.49  -0.02  -0.01  -0.22  +1.08
 9.5  +7.99  -0.48  0.48  -0.02  -0.01  -0.21  +1.07
```

## Pole lean from vertical (every 0.1 s for the first 3 s, then every 0.5 s; rad; falls at 0.38 total)
```
   t  forward    left   total
 0.0   +0.00   +0.00    0.00
 0.1   +0.04   -0.01    0.04
 0.2   +0.00   +0.01    0.01
 0.3   -0.08   -0.03    0.08
 0.4   -0.12   -0.05    0.13
 0.5   -0.16   -0.04    0.17
 0.6   -0.22   +0.09    0.24
 0.7   -0.13   +0.19    0.23
 0.8   -0.01   +0.32    0.32
 0.9   +0.22   +0.34    0.40  <-- fell
 1.0   +0.30   +0.28    0.40
 1.1   +0.23   +0.21    0.31
 1.2   +0.00   +0.14    0.14
 1.3   -0.28   -0.09    0.29
 1.4   -0.19   -0.17    0.26
 1.5   +0.05   -0.24    0.25
 1.6   +0.29   -0.27    0.39
 1.7   +0.28   -0.22    0.35
 1.8   +0.18   -0.26    0.31
 1.9   +0.21   -0.18    0.27
 2.0   +0.13   -0.17    0.21
 2.1   +0.07   -0.13    0.15
 2.2   -0.07   -0.03    0.07
 2.3   -0.20   +0.01    0.20
 2.4   -0.10   +0.05    0.11
 2.5   -0.04   +0.01    0.04
 2.6   +0.02   +0.02    0.03
 2.7   +0.00   +0.07    0.07
 2.8   -0.04   +0.14    0.14
 2.9   +0.05   +0.15    0.16
 3.0   +0.06   +0.12    0.13
 3.5   +0.00   -0.03    0.03
 4.0   +0.01   -0.09    0.09
 4.5   -0.03   +0.01    0.03
 5.0   -0.01   +0.01    0.02
 5.5   -0.02   -0.05    0.06
 6.0   -0.02   -0.04    0.04
 6.5   -0.03   -0.00    0.03
 7.0   -0.02   -0.00    0.02
 7.5   -0.02   -0.01    0.02
 8.0   -0.02   -0.02    0.03
 8.5   -0.03   -0.02    0.03
 9.0   -0.02   +0.00    0.02
 9.5   -0.02   +0.01    0.02
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##.####...##...##...##..####..##...##...##...##...##...##...##...##...##...##...##...##...##...##
FR: .##...#...##...###..###...#....##..###..###..###..###..###..###..###..###..###..###..###..###..###..
BL: .##..##...###...#....##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BR: ..###....#..#.#..#.#...##...##...##..###...##...##...##..###...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.49
- abd: actual min/mean/max = -0.18/-0.01/+0.06, target min/mean/max = -0.05/+0.00/+0.05, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.78/-0.46/+0.04, target min/mean/max = -0.77/-0.47/-0.11, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.95/+1.37, target min/mean/max = +0.51/+0.93/+1.38, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.46
- abd: actual min/mean/max = -0.13/-0.06/+0.09, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.89/-0.51/+0.00, target min/mean/max = -0.87/-0.50/-0.06, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.00/+1.54, target min/mean/max = +0.13/+0.99/+1.53, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.48
- abd: actual min/mean/max = -0.03/+0.05/+0.10, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.78/-0.48/+0.00, target min/mean/max = -0.73/-0.48/-0.10, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.06/+1.39, target min/mean/max = +0.28/+1.04/+1.38, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.52
- abd: actual min/mean/max = -0.13/-0.08/+0.05, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.73/-0.43/+0.00, target min/mean/max = -0.73/-0.45/-0.08, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.92/+1.31, target min/mean/max = +0.38/+0.89/+1.31, mean |tracking error| = 0.09 rad, torque-saturated 1% of the time
- controller errors: none
