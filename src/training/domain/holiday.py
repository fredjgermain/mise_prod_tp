# import pandas as pd 
# from sklearn.compose import ColumnTransformer
# from sklearn.preprocessing import OneHotEncoder

# import common.domain.holiday as holiday 


# def holiday_features(_df:pd.DataFrame) -> pd.DataFrame: 
#     encode = ColumnTransformer(
#         [
#             ("date", "passthrough", ["date"]),
#             ("holiday", OneHotEncoder(drop=[""], handle_unknown="ignore", sparse_output=False, dtype=int), ["holiday"])
#         ],
#         remainder="passthrough",
#         verbose_feature_names_out=False, 
#     )
#     encode.set_output(transform="pandas") 
#     # one hot-encoding 
#     #return _df.copy() 
#     return encode.fit_transform(_df) 


# # config 
# holiday_config = (
#     holiday.CURATED_TABLE, 
#     holiday.HolidayCuratedSchema, 
#     holiday_features, 
# )
