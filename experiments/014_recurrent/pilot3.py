from pilot import run,get_context,product,pd
if __name__=='__main__':
    with get_context('fork').Pool(6) as pool:
        rows=pool.map(run,product(['aligned'],[1,3,10],[401,402],[1200]))
    pd.DataFrame(sum(rows,[])).to_csv('pilot3.csv',index=False,float_format='%.10g')
