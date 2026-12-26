"""Cấu hình trung tâm cho toàn bộ project Food Delivery Time Prediction.

Mọi đường dẫn, tên cột, thiết lập chống data leakage và random seed đều tập trung
tại đây để đảm bảo cả 10 mô hình sử dụng CÙNG một thiết lập thực nghiệm công bằng.
"""

from pathlib import Path

                                  
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT_DIR / "outputs"

FIGURES_DIR = OUTPUT_DIR / "figures"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
METRICS_DIR = OUTPUT_DIR / "metrics"
MODELS_DIR = OUTPUT_DIR / "models"

TRAIN_PATH = RAW_DIR / "train.csv"
TEST_PATH = RAW_DIR / "test.csv"

                                                                                
TARGET_COLUMN_CANDIDATES = [
    "Time_taken(min)",
    "Time_taken (min)",
    "Time_taken",
]
TARGET_COLUMN = "Time_taken"

                                              
COORDINATE_COLUMNS = [
    "Restaurant_latitude",
    "Restaurant_longitude",
    "Delivery_location_latitude",
    "Delivery_location_longitude",
]

                                                                                
NUMERIC_RAW_COLUMNS = [
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "Vehicle_condition",
    "multiple_deliveries",
] + COORDINATE_COLUMNS

                                                         
TRAFFIC_MAP = {
    "Low": 1,
    "Medium": 2,
    "High": 3,
    "Jam": 4,
}

                                 
FESTIVAL_MAP = {
    "No": 0,
    "Yes": 1,
}

                                                                         
                                                                                  
                                                                                                                    
                                                                            
                                                                                        
DROP_AFTER_FE_COLUMNS = [
    "ID",
    "Delivery_person_ID",
    "Order_Date",
    "Time_Orderd",
    "Time_Order_picked",
    "order_minutes",
    "picked_minutes",
    "Road_traffic_density",
    "Festival",
    "Restaurant_latitude",
    "Restaurant_longitude",
    "Delivery_location_latitude",
    "Delivery_location_longitude",
]

                                                                           
                                                                    
                                                                           
                                                                          
                                                                                        
                                                             
                                                                                                
USE_PREP_TIME = True

                                              
RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

                                                                         
RUN_CV = False
CV_FOLDS = 5

                                                                                  
                                                                            
SVR_MAX_TRAIN = 12000
