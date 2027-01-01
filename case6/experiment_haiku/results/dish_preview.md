# Iteration 13 RE-RUN WITH THE DISH (preview, not a round) results

**SCORE (torso +x when the ball left the dish, or at 10s if it never did): +1.586 m**

- BALL: LEFT THE DISH at t = 4.08 s (passed the rim at 0.09 m). The score froze there. The creature itself went on to x = +7.143 m by 10s, which does not count.
- final torso position: x=+7.143 y=-1.764 z=0.485 (started at x=0, y=0, z=0.56)
- final torso roll=+0.01 pitch=+0.00 yaw=-0.24 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far) -- iterations 1-10 carried nothing, 11-13 a pole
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
- iter 13: +7.164 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.00  +0.00  0.53  -0.00  -0.00  +0.00  +0.03
 1.0  +0.02  +0.01  0.52  +0.00  -0.01  -0.02  +0.10
 1.5  +0.10  +0.00  0.51  +0.01  -0.02  +0.02  +0.34
 2.0  +0.27  -0.00  0.50  +0.03  -0.00  +0.09  +0.43
 2.5  +0.49  +0.01  0.49  +0.04  -0.00  +0.01  +0.57
 3.0  +0.78  -0.01  0.49  +0.04  -0.00  -0.12  +0.72
 3.5  +1.14  -0.09  0.49  +0.06  +0.02  -0.25  +0.90
 4.0  +1.52  -0.22  0.49  +0.07  +0.04  -0.34  +1.03
 4.5  +1.93  -0.36  0.49  +0.02  +0.01  -0.37  +1.09
 5.0  +2.40  -0.51  0.49  -0.05  -0.03  -0.36  +1.04
 5.5  +2.85  -0.65  0.49  -0.04  +0.00  -0.25  +0.91
 6.0  +3.32  -0.80  0.49  +0.03  +0.01  -0.27  +1.16
 6.5  +3.78  -0.91  0.49  -0.01  -0.01  -0.31  +1.06
 7.0  +4.27  -1.04  0.49  -0.05  -0.02  -0.27  +1.00
 7.5  +4.75  -1.16  0.49  -0.01  -0.00  -0.21  +1.07
 8.0  +5.22  -1.28  0.49  +0.02  +0.01  -0.26  +1.10
 8.5  +5.69  -1.40  0.49  -0.00  -0.01  -0.29  +1.09
 9.0  +6.18  -1.52  0.49  -0.04  -0.02  -0.28  +1.04
 9.5  +6.66  -1.65  0.49  -0.02  -0.01  -0.22  +1.05
```

## Ball position in the dish (every 0.2 s; metres from the centre, torso frame; rim at 0.09)
```
   t  forward     left  distance
 0.0   +0.000   +0.000     0.000
 0.2   +0.001   -0.006     0.006
 0.4   -0.004   +0.005     0.007
 0.6   -0.009   +0.020     0.022
 0.8   -0.012   +0.011     0.016
 1.0   -0.015   -0.025     0.029
 1.2   -0.016   -0.018     0.024
 1.4   -0.023   -0.015     0.028
 1.6   -0.044   -0.019     0.048
 1.8   -0.049   +0.001     0.049
 2.0   -0.013   +0.019     0.023
 2.2   +0.015   +0.007     0.016
 2.4   +0.005   -0.028     0.028
 2.6   +0.001   -0.065     0.065
 2.8   -0.052   -0.048     0.071
 3.0   -0.058   -0.018     0.061
 3.2   -0.039   +0.025     0.046
 3.4   -0.043   +0.051     0.067
 3.6   +0.012   +0.017     0.021
 3.8   +0.025   -0.021     0.032
 4.0   +0.019   -0.058     0.061  <-- left the dish
 4.2   +0.022   -0.090     0.093
 4.4   -0.030   -0.051     0.059
 4.6   -0.059   -0.016     0.061
 4.8   -0.067   +0.051     0.084
 5.0   -0.014   +0.072     0.074
 5.2   +0.036   +0.052     0.063
 5.4   +0.061   +0.026     0.066
 5.6   +0.068   -0.020     0.071
 5.8   -0.019   -0.030     0.036
 6.0   -0.095   -0.030     0.100
 6.2   -0.080   -0.026     0.084
 6.4   -0.025   +0.001     0.025
 6.6   +0.051   +0.011     0.053
 6.8   +0.057   +0.038     0.069
 7.0   +0.045   +0.048     0.066
 7.2   +0.002   +0.035     0.035
 7.4   -0.069   +0.020     0.072
 7.6   -0.072   -0.024     0.076
 7.8   -0.045   -0.034     0.057
 8.0   +0.023   -0.033     0.040
 8.2   +0.081   -0.013     0.082
 8.4   +0.052   +0.026     0.058
 8.6   -0.002   +0.029     0.029
 8.8   -0.079   +0.032     0.085
 9.0   -0.082   +0.010     0.082
 9.2   -0.028   -0.004     0.029
 9.4   +0.024   +0.004     0.024
 9.6   +0.081   -0.001     0.081
 9.8   +0.050   +0.007     0.051
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: .#####..###..###.###...##...##...##...##...##...##..###...##...##...##...##...##...##...##...##...##
FR: .########.###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BL: .#######.####..###...##...##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BR: .#####.###..###...###.###..###..###..###...##...##...##...##...##...##...##..###...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.53
- abd: actual min/mean/max = -0.06/-0.00/+0.07, target min/mean/max = -0.04/-0.00/+0.02, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.75/-0.43/+0.00, target min/mean/max = -0.75/-0.42/-0.14, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.86/+1.33, target min/mean/max = +0.27/+0.85/+1.34, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.53
- abd: actual min/mean/max = -0.12/-0.06/+0.02, target min/mean/max = -0.06/-0.05/-0.00, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.89/-0.46/+0.00, target min/mean/max = -0.87/-0.45/-0.06, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.90/+1.53, target min/mean/max = +0.13/+0.90/+1.53, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.54
- abd: actual min/mean/max = +0.00/+0.06/+0.11, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.76/-0.43/+0.00, target min/mean/max = -0.73/-0.43/-0.10, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.96/+1.38, target min/mean/max = +0.28/+0.94/+1.38, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.60
- abd: actual min/mean/max = -0.15/-0.08/+0.00, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.75/-0.42/+0.00, target min/mean/max = -0.74/-0.43/-0.02, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.89/+1.32, target min/mean/max = +0.04/+0.86/+1.33, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
