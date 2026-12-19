import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style='whitegrid')
df=pd.read_csv('Ecommerce Customers.csv')
print(df.head().to_string(index=False))
df.info()
print(df.describe().to_string())

print('Missing values:',df.isna().sum().sum())
print('Duplicate records:',df.duplicated().sum())
df=df.dropna().drop_duplicates()
features=['Avg. Session Length','Time on App','Time on Website','Length of Membership']
X=df[features]; y=df['Yearly Amount Spent']
print('Rows:',len(df),'Features:',features)

sns.pairplot(df[features+['Yearly Amount Spent']],corner=True,height=1.5)
plt.show()
plt.figure(figsize=(7,5));sns.heatmap(df[features+['Yearly Amount Spent']].corr(),annot=True,fmt='.2f',cmap='coolwarm');plt.tight_layout();plt.show()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.30,random_state=101)
model=LinearRegression().fit(X_train,y_train)
print('Intercept:',model.intercept_)
print(pd.Series(model.coef_,index=features))

from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
pred=model.predict(X_test)
mae=mean_absolute_error(y_test,pred); mse=mean_squared_error(y_test,pred); rmse=np.sqrt(mse); r2=r2_score(y_test,pred)
print(f"MAE: {mae:.4f}",f"MSE: {mse:.4f}",f"RMSE: {rmse:.4f}",f"R2: {r2:.4f}",sep=chr(10))
fig,ax=plt.subplots(1,2,figsize=(10,4))
ax[0].scatter(y_test,pred,alpha=.7);lo=min(y_test.min(),pred.min());hi=max(y_test.max(),pred.max());ax[0].plot([lo,hi],[lo,hi],'r--');ax[0].set(xlabel='Actual spending',ylabel='Predicted spending')
sns.histplot(y_test-pred,bins=20,ax=ax[1]);ax[1].set_title('Residuals');fig.tight_layout();plt.show()