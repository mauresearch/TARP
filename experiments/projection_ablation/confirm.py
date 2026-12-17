from experiment import Pool,setup,evaluate,modes,pd
if __name__=='__main__':
    jobs=[(m,4.,i) for i in range(101,121) for m in modes]
    with Pool(7,initializer=setup) as workers:
        pd.DataFrame(workers.map(evaluate,jobs,chunksize=1)).to_csv('results/extra_runs.csv',index=False)
