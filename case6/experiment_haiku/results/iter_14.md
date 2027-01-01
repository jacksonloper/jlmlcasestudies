# Iteration 14 results

**SCORE (torso +x when the ball left the dish, or at 10s if it never did): +0.069 m**

- BALL: LEFT THE DISH at t = 1.84 s (passed the rim at 0.09 m). The score froze there. The creature itself went on to x = +4.087 m by 10s, which does not count.
- final torso position: x=+4.087 y=-0.363 z=0.485 (started at x=0, y=0, z=0.56)
- final torso roll=-0.01 pitch=-0.00 yaw=-0.12 rad; upside down: False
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
- iter 14: +0.069 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.01  +0.02  0.53  -0.00  -0.00  -0.00  +0.01
 1.0  +0.01  +0.02  0.52  -0.03  +0.01  +0.05  +0.23
 1.5  +0.00  -0.04  0.52  +0.08  -0.01  +0.06  +0.03
 2.0  +0.11  +0.03  0.50  -0.03  -0.04  -0.07  +0.21
 2.5  +0.22  -0.01  0.50  +0.07  +0.03  -0.02  +0.34
 3.0  +0.35  -0.00  0.49  -0.01  -0.02  -0.08  +0.38
 3.5  +0.58  -0.01  0.49  -0.01  -0.00  -0.09  +0.47
 4.0  +0.83  -0.05  0.49  +0.02  +0.01  -0.16  +0.65
 4.5  +1.10  -0.05  0.49  -0.06  -0.03  -0.17  +0.51
 5.0  +1.37  -0.10  0.49  +0.01  +0.01  -0.11  +0.56
 5.5  +1.62  -0.13  0.49  -0.00  +0.00  -0.17  +0.66
 6.0  +1.90  -0.13  0.49  -0.07  -0.03  -0.16  +0.47
 6.5  +2.17  -0.18  0.49  +0.01  +0.01  -0.10  +0.59
 7.0  +2.43  -0.20  0.49  -0.00  -0.00  -0.15  +0.64
 7.5  +2.70  -0.22  0.49  -0.05  -0.02  -0.14  +0.52
 8.0  +2.98  -0.25  0.48  -0.01  +0.00  -0.11  +0.58
 8.5  +3.25  -0.28  0.49  -0.01  -0.00  -0.14  +0.62
 9.0  +3.53  -0.30  0.49  -0.02  -0.01  -0.15  +0.58
 9.5  +3.80  -0.33  0.49  -0.03  -0.01  -0.15  +0.57
```

## Ball position in the dish (every 0.2 s; metres from the centre, torso frame; rim at 0.09)
```
   t  forward     left  distance
 0.0   +0.000   +0.000     0.000
 0.2   +0.001   -0.006     0.006
 0.4   -0.012   -0.006     0.013
 0.6   -0.003   +0.027     0.027
 0.8   +0.020   +0.036     0.042
 1.0   -0.020   -0.038     0.042
 1.2   -0.036   -0.048     0.060
 1.4   +0.023   +0.039     0.045
 1.6   +0.033   +0.056     0.065
 1.8   -0.044   -0.045     0.063  <-- left the dish
 2.0   -0.064   -0.162     0.174
 2.2   -0.052   -0.113     0.124
 2.4   -0.007   +0.056     0.056
 2.6   +0.066   +0.156     0.170
 2.8   +0.071   +0.108     0.129
 3.0   +0.027   -0.044     0.052
 3.2   -0.057   -0.161     0.171
 3.4   -0.132   -0.126     0.182
 3.6   -0.089   -0.001     0.089
 3.8   -0.003   +0.128     0.128
 4.0   +0.064   +0.154     0.166
 4.2   +0.099   +0.059     0.116
 4.4   +0.045   -0.069     0.083
 4.6   -0.033   -0.132     0.136
 4.8   -0.124   -0.058     0.137
 5.0   -0.097   +0.077     0.124
 5.2   +0.028   +0.141     0.144
 5.4   +0.095   +0.090     0.131
 5.6   +0.104   -0.036     0.110
 5.8   +0.012   -0.122     0.123
 6.0   -0.059   -0.101     0.117
 6.2   -0.095   +0.025     0.098
 6.4   -0.074   +0.152     0.168
 6.6   +0.030   +0.165     0.168
 6.8   +0.093   +0.046     0.103
 7.0   +0.085   -0.113     0.142
 7.2   +0.011   -0.189     0.190
 7.4   -0.082   -0.111     0.137
 7.6   -0.092   +0.059     0.110
 7.8   -0.051   +0.202     0.209
 8.0   +0.033   +0.204     0.207
 8.2   +0.103   +0.060     0.119
 8.4   +0.061   -0.126     0.140
 8.6   -0.012   -0.222     0.222
 8.8   -0.101   -0.146     0.177
 9.0   -0.100   +0.038     0.107
 9.2   -0.019   +0.193     0.194
 9.4   +0.057   +0.208     0.215
 9.6   +0.107   +0.087     0.138
 9.8   +0.040   -0.088     0.097
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: .#.#####.######...###.###...###..##...##...###..##...##...###..##...##...###..##...##...##...##...##
FR: .###########...###...##..###...##..###..###..###..###..###..###..###..###..###..###..###..###..###..
BL: .######.#####...##..###...##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BR: .#########...#######...##..###...##..###...##...##..###...##...##..###...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.60
- abd: actual min/mean/max = -0.08/-0.01/+0.05, target min/mean/max = -0.03/+0.00/+0.02, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.70/-0.41/+0.05, target min/mean/max = -0.69/-0.42/-0.02, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.87/+1.32, target min/mean/max = +0.04/+0.84/+1.32, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.56
- abd: actual min/mean/max = -0.11/-0.05/+0.02, target min/mean/max = -0.06/-0.05/-0.00, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.72/-0.44/+0.00, target min/mean/max = -0.71/-0.44/-0.06, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.89/+1.35, target min/mean/max = +0.13/+0.88/+1.35, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.53
- abd: actual min/mean/max = -0.02/+0.06/+0.10, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.68/-0.43/+0.00, target min/mean/max = -0.67/-0.43/-0.10, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.98/+1.38, target min/mean/max = +0.28/+0.96/+1.38, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.61
- abd: actual min/mean/max = -0.14/-0.08/+0.00, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.68/-0.43/+0.00, target min/mean/max = -0.68/-0.44/-0.02, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.89/+1.30, target min/mean/max = +0.04/+0.87/+1.31, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
