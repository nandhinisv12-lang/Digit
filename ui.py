from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten,Dense
(x_train,y_train),(x_test,y_test)=mnist.load_data()
x_train=x_train/255.0
x_test=x_test/255.0
model=Sequential([
     Flatten(input_shape=(28,28)),
     Dense(128,activation='relu'),
     Dense(10,activation='softmax')

])
model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
model.fit(x_train,y_train,epochs=2)
loss,accuracy=model.evaluate(x_test,y_test)
prediction=model.predict(x_test[0:1])
import numpy as np
predicted_digit=np.argmax(prediction)
print(predicted_digit)
print("Predicted:",predicted_digit)
print("Actual:",y_test[0])
print("Accuracy:",accuracy)
print("Loss:",loss)

model.save("digit_model.h5")