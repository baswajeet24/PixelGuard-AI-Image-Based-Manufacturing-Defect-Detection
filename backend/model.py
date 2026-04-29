from tensorflow.keras import layers, models

def build_autoencoder():
    input_shape = (128, 128, 1)

    # Encoder
    encoder = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2), padding='same'),

        layers.Conv2D(16, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2), padding='same')
    ])

    # Decoder
    decoder = models.Sequential([
        layers.Conv2D(16, (3,3), activation='relu', padding='same'),
        layers.UpSampling2D((2,2)),

        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.UpSampling2D((2,2)),

        layers.Conv2D(1, (3,3), activation='sigmoid', padding='same')
    ])

    input_img = layers.Input(shape=input_shape)
    encoded = encoder(input_img)
    decoded = decoder(encoded)

    autoencoder = models.Model(input_img, decoded)
    autoencoder.compile(optimizer='adam', loss='mse')

    return autoencoder