== ETLPipeline 
- config 
- context 

+ run(interval) -> ETLReport 
    // reset context 

    source = self.config.source 

    raw_table = self.config.raw_table 
    curated_table = self.config.curated_table 
    quarantine_table = self.config.quarantine_table 

    pre_validation = self.config.pre_validation 
    transformer = self.config.transformer 
    post_validation = self.config.post_validation 

    try
        // extraction 
        raw = self._extraction(interval)
        written = self.config.repo.upsert(raw_table, wrapped(raw)? ) 
        if len raw and len written not the same, throw upsert error ? 

        // transformation 
        trf, quarantined = self._transform(raw) 
        self.config.repo.upsert(quarantined_table, wrapped(quarantined)? ) 

        // continuity validation (curated + trf). 
        self._continuity_validation(trf) 

        // loading 
        self._loading(trf) 
        return ETLReport(self.config, self.context) 



+ _extraction() 
    curated_interval = self.repo.read(curated_table, ?interval?date?) 
    '''assume curated_interval has no inside missing datetime, which should have been caught by validation before loading.'''
    missing_interval = interval - curated_interval 
    
    return = source.fetch(missing_interval) 



+ _transformation(raw) 
    valid_raw, quarantined_raw = pre_validation(raw) 
    trf = transformer(valid_raw) 
    valid_trf, quarantined_trf = post_validation(trf) 
    quarantined = quarantined_raw + quarantined_trf 

    return valid_trf, quarantined 



+ _continuity_validation(trf) 
    curated_interval = self.repo.read(curated_table, ?interval?date?) 
    curated_interval + valid_trf_interval is continuous interval? 



+ _loading(trf) 
    self.config.repo.upsert(curated_table, trf) 
