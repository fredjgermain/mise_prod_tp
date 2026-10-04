

source = [ 
    etlconfig # weather 
    etlconfig # taxi 
    etlconfig # holiday 
]

for config in sources: 

    repo = Repository() # etlreport table and repository 
    pipeline = ETLPipeline(config) 
    report = pipeline.run(interval) 
