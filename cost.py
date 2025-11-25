import numpy as np
import matplotlib.pyplot as plt

x_train = np.array([1.0, 2.0])           #(size in 1000 square feet)
y_train = np.array([300.0, 500.0])           #(price in 1000s of dollars)

def compute_cost(x,y,w,b):
    m=x.shape[0]
    cost = 0
    for i in range(m):
        f_wb=(w*x[i] + b)
        cost = cost + (f_wb - y[i])**2
    total_cost = cost/2*m
    return total_cost

w=195
b=100

print(compute_cost(x_train,y_train,w,b))
x_line = np.linspace(0, 3, 100)
y_line = w * x_line + b

plt.scatter(x_train, y_train, marker='x', s=100, label="Training Data")
plt.plot(x_line, y_line, label="Prediction Line")
plt.xlabel("Size (1000 sqft)")
plt.ylabel("Price (1000s of dollars)")
plt.title("Linear Regression Plot")
plt.legend()
plt.grid(True)
plt.show()
