import pandas as pd
df = pd.read_csv("student_performance.csv")
df["Pass/Fail"] = df["Final_Score"].apply(lambda x:"Pass" if x <= 40 else "Fail" )
X=df[["Hours_Studied","Attendance","Previous_Score","Sleep_Hours","Participation"]]
y =df["Final_Score"]
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state =42)
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
from sklearn.metrics import r2_score

print("R^2 Score :",r2_score(y_test,y_pred))
