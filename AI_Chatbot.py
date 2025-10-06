import os
import json
import random
import numpy as np
import nltk
from nltk import WordNetLemmatizer
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

nltk.download('punkt')
nltk.download('wordnet')

def validate_json_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)  # Try parsing

        # Optional: pretty-print JSON back to the file
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

        print(f" '{file_path}' is a valid JSON file with {len(data.get('intents', []))} intents.")
        return True

    except json.JSONDecodeError as e:
        print(f" JSON format error in '{file_path}':")
        print(f" {e.msg} (line {e.lineno}, column {e.colno})")
        return False
    except Exception as e:
        print(f" Error reading '{file_path}': {e}")
        return False


class ChatbotModel(nn.Module):
    def __init__(self, input_size, output_size):
        super(ChatbotModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


class ChatbotAssistant:
    def __init__(self, intents_path, function_mappings=None):
        self.model = None
        self.intents_path = intents_path
        self.documents = []
        self.intents = []
        self.vocabulary = []
        self.intents_responses = {}
        self.function_mappings = function_mappings
        self.X = None
        self.y = None

    @staticmethod
    def tokenize_and_lemmatize(text):
        lemmatizer = nltk.WordNetLemmatizer()
        words = nltk.word_tokenize(text)
        return [lemmatizer.lemmatize(word.lower()) for word in words]

    def bag_of_words(self, words):
        return [1 if word in words else 0 for word in self.vocabulary]

    def parse_intents(self):
        if os.path.exists(self.intents_path):
            with open(self.intents_path, 'r', encoding='utf-8') as f:
                intents = json.load(f)

            for intent in intents['intents']:
                if intent['tag'] not in self.intents:
                    self.intents.append(intent['tag'])
                    self.intents_responses[intent['tag']] = intent['responses']

                for pattern in intent['patterns']:
                    pattern_words = self.tokenize_and_lemmatize(pattern)
                    self.vocabulary.extend(pattern_words)
                    self.documents.append((pattern_words, intent['tag']))

            self.vocabulary = sorted(set(self.vocabulary))

    def prepare_data(self):
        bags = []
        indices = []

        for document in self.documents:
            words = document[0]
            bag = self.bag_of_words(words)
            intent_index = self.intents.index(document[1])
            bags.append(bag)
            indices.append(intent_index)

        self.X = np.array(bags)
        self.y = np.array(indices)

    def train_model(self, batch_size, epochs, lr):
        X_tensor = torch.tensor(self.X, dtype=torch.float32)
        y_tensor = torch.tensor(self.y, dtype=torch.long)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model = ChatbotModel(self.X.shape[1], len(self.intents))

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        for epoch in range(epochs):
            running_loss = 0.0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            print(f"Epoch {epoch+1}/{epochs} Loss: {running_loss/len(loader):.4f}")

    def save_model(self, model_path, dimension_path):
        torch.save(self.model.state_dict(), model_path)
        with open(dimension_path, 'w') as f:
            json.dump({'input_size': self.X.shape[1], 'output_size': len(self.intents)}, f)

    def load_model(self, model_path, dimension_path):
        with open(dimension_path, 'r') as f:
            dimension = json.load(f)
        self.model = ChatbotModel(dimension['input_size'], dimension['output_size'])
        self.model.load_state_dict(torch.load(model_path))

    def process_message(self, input_message):
        words = self.tokenize_and_lemmatize(input_message)
        bag = self.bag_of_words(words)
        bag_tensor = torch.tensor([bag], dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            predictions = self.model(bag_tensor)

        predictions_class_index = torch.argmax(predictions, dim=1).item()
        predictions_intent = self.intents[predictions_class_index]

        if self.function_mappings and predictions_intent in self.function_mappings:
            self.function_mappings[predictions_intent]()

        if self.intents_responses[predictions_intent]:
            return random.choice(self.intents_responses[predictions_intent])
        else:
            return None


def get_stocks():
    stocks = ['APPLE', 'META', 'NVIDIA', 'MICROSOFT', 'GOOGLE']
    print(random.sample(stocks, 3))


if __name__ == '__main__':
    intents_file = 'intents.json'

    # Validate before running
    if not validate_json_file(intents_file):
        print(" Please fix your 'intents.json' before continuing.")
        exit()

    assistant = ChatbotAssistant(intents_file, function_mappings={'stocks': get_stocks})
    assistant.parse_intents()


    # assistant.prepare_data()
    # assistant.train_model(batch_size=8, lr=0.001, epochs=100)
    # assistant.save_model('chatbot_model.pth', 'dimensions.json')

    assistant.load_model('chatbot_model.pth', 'dimensions.json')

    while True:
        message = input('Enter a message: ')
        if message == '/quit':
            break

        response = assistant.process_message(message)
        if response:
            print("Bot:", response)
        else:
            print("Bot: Sorry, I didn’t understand that.")
