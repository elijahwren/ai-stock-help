from sklearn.metrics import mean_absolute_error

def evaluate_model(model, X_test, y_test):

    #generate predictions on unseen data
    predictions = model.predict(X_test)

    #calculate average absolute prediction error
    mae = mean_absolute_error(y_test, predictions)
    return mae, predictions
