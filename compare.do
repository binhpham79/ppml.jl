* Run in the folder that contains test_data.csv
import delimited "test_data.csv", clear
timer clear
timer on 1
ppmlhdfe y x1 x2 x3, absorb(et it pair) vce(cluster pair) d
timer off 1
timer list
