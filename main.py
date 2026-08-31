from sklearn.datasets import fetch_california_housing
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import seaborn as sns

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error



data = fetch_california_housing()
X = data.data
y = data.target
#DataFrame 으로 만들어서 현재 경로에 california_housing.csv 이름의 파일로 저장
print (data.target_names)
print(data.feature_names)
features=['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude']
df = pd.DataFrame(X, columns=features)
df.to_csv('california_housing.csv')

#데이터 정보 확인
print(df.shape)
print(df.describe())
# 칼럼별 결측치 갯수 파악할 것
print(df.isnull().sum())


# 가격의 분포를 히스토그램으로 확인
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(y, bins=20, color="tab:red", edgecolor="black", alpha=0.7)
ax.set_title("히스토그램 (가격의 분포)")

plt.show()

X,y=fetch_california_housing(return_X_y=True)
# random_state 는 42 로 고정
# 학습용,시험용 분리할 것
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
# StandardScaler 적용할 것
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
#모델
# LinearRegression 모델 만들기
m=LinearRegression ()
# 학습 데이터로 학습 시키기
m.fit(X_train,y_train)
# 결과 예측해보기
y_pred = m.predict(X_test)

mae=mean_absolute_error(y_test,y_pred)
rmse= np.sqrt(mean_squared_error(y_test,y_pred))
r2=r2_score(y_test,y_pred)
print("R2:",r2)
print("MAE:",mae)
print("RMSE:",rmse)
x=np.mean(np.abs((y_test-y_pred)/y_test)*100)
print(x)
