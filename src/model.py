from sklearn.linear_model import LinearRegression
import joblib

def train_model(X_train, y_train):

    #create model instance
    model = LinearRegression()

    #fit the model to the training data
    model.fit(X_train, y_train)

    #model now learned weights for each feature
    return model

def save_model(model, path):

    #serialized model so can be used later
    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)
