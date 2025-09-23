import os
import random
from shutil import copyfile

def data_preparation():
    try:
        # os.makedirs(r'C:\tmp\cats-v-dogs', exist_ok=True)
        # os.makedirs(r'C:\tmp\cats-v-dogs\training', exist_ok=True)
        # os.makedirs(r'C:\tmp\cats-v-dogs\testing', exist_ok=True)
        # os.makedirs(r'C:\tmp\cats-v-dogs\training\cats', exist_ok=True)
        # os.makedirs(r'C:\tmp\cats-v-dogs\training\dogs', exist_ok=True)
        # os.makedirs(r'C:\tmp\cats-v-dogs\testing\cats', exist_ok=True)
        # os.makedirs(r'C:\tmp\cats-v-dogs\testing\dogs', exist_ok=True)
        os.mkdir('/tmp/cats-v-dogs')
        os.mkdir('/tmp/cats-v-dogs/training')
        os.mkdir('/tmp/cats-v-dogs/testing')
        os.mkdir('/tmp/cats-v-dogs/training/cats')
        os.mkdir('/tmp/cats-v-dogs/training/dogs')
        os.mkdir('/tmp/cats-v-dogs/testing/cats')
        os.mkdir('/tmp/cats-v-dogs/testing/dogs')
    except OSError:
        pass

    def split_data(SOURCE, TRAINING, TESTING, SPLIT_SIZE):
        files = []

        for filename in os.listdir(SOURCE):
            file = SOURCE + filename

            if os.path.getsize(file) > 0:
                files.append(filename)
            else:
                print(filename + " is zero length, so ignoring.")

        training_length = int(len(files) * SPLIT_SIZE)
        testing_length = int(len(files) - training_length)
        shuffled_set = random.sample(files, len(files))
        training_set = shuffled_set[0:training_length]
        testing_set = shuffled_set[:testing_length]

        for filename in training_set:
            this_file = SOURCE + filename
            destination = TRAINING + filename
            copyfile(this_file, destination)

        for filename in testing_set:
            this_file = SOURCE + filename
            destination = TESTING + filename
            copyfile(this_file, destination)

    # CAT_SOURCE_DIR = r"C:\Users\grigo\Desktop\Python-TensorFlow\Cat or Dog Python\dog-vs-cat\Cat\\"
    # TRAINING_CATS_DIR = r"C:\tmp\cats-v-dogs\training\cats\\"
    # TESTING_CATS_DIR = r"C:\tmp\cats-v-dogs\testing\cats\\"
    
    # DOG_SOURCE_DIR = r"C:\Users\grigo\Desktop\Python-TensorFlow\Cat or Dog Python\dog-vs-cat\Dog\\"
    # TRAINING_DOGS_DIR = r"C:\tmp\cats-v-dogs\training\dogs\\"
    # TESTING_DOGS_DIR = r"C:\tmp\cats-v-dogs\testing\dogs\\"

    CAT_SOURCE_DIR = r"C:\Users\grigo\Desktop\Python-TensorFlow\Cat or Dog Python\dog-vs-cat\Cat\\"
    TRAINING_CATS_DIR = "/tmp/cats-v-dogs/training/cats/"
    TESTING_CATS_DIR = "/tmp/cats-v-dogs/testing/cats/"

    DOG_SOURCE_DIR = r"C:\Users\grigo\Desktop\Python-TensorFlow\Cat or Dog Python\dog-vs-cat\Dog\\"
    TRAINING_DOGS_DIR = "/tmp/cats-v-dogs/training/dogs/"
    TESTING_DOGS_DIR = "/tmp/cats-v-dogs/testing/dogs/"
    
    split_size = .9
    split_data(CAT_SOURCE_DIR, TRAINING_CATS_DIR, TESTING_CATS_DIR, split_size)
    split_data(DOG_SOURCE_DIR, TRAINING_DOGS_DIR, TESTING_DOGS_DIR, split_size)
