import torch
from pilot import run,get_context,product,pd
if __name__=='__main__':
    with get_context('fork').Pool(6) as pool:
        rows=pool.map(run,product(['split'],[1,3,10],[401,402],[2400]))
    pd.DataFrame(sum(rows,[])).to_csv('pilot2.csv',index=False,float_format='%.10g')
