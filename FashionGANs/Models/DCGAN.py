import torch.nn as nn


class FeatureExtractor(nn.Module):
    def __init__(self, ngpu: int, nc: int, ndf: int, is_critic: bool = False, ):
        super(FeatureExtractor, self).__init__()
        self.ngpu = ngpu
        self.nc = nc
        self.n_disc_features = ndf
        self.is_critic = is_critic
        self.layer1 = FeatureBlock(self.nc, self.n_disc_features, is_critic=True)
        self.layer2 = FeatureBlock(self.n_disc_features, self.n_disc_features * 2, self.is_critic)
        self.layer3 = FeatureBlock(self.n_disc_features * 2, self.n_disc_features * 4, self.is_critic)
        self.layer4 = FeatureBlock(self.n_disc_features * 4, self.n_disc_features * 8, self.is_critic)
        self.layer5 = nn.Conv2d(self.n_disc_features * 8, 1, 4, 1, 0, bias=False)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        if not self.is_critic:
            x = nn.Sigmoid()(x)
        return x

class FeatureBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int, is_critic: bool = False):
        super(FeatureBlock, self).__init__()
        self.is_critic = is_critic
        self.in_features = in_features
        self.out_features = out_features
        self.conv = nn.Conv2d(self.in_features, self.out_features, 4, 2, 1, bias=False)
        if not self.is_critic:
            self.bn = nn.BatchNorm2d(self.out_features)
        else:
            self.bn = None
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        x = self.relu(x)
        return x


class Generator(nn.Module):
    def __init__(self, ngpu, nc, nz, ngf):
        super(Generator, self).__init__()
        self.ngpu = ngpu
        self.nc = nc
        self.noise_vector = nz
        self.n_gen_features = ngf
        self.main = nn.Sequential(
            # input is Z, going into a convolution
            nn.ConvTranspose2d(self.noise_vector, self.n_gen_features * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(self.n_gen_features * 8),
            nn.ReLU(True),
            # state size. (ngf*8) x 4 x 4
            nn.ConvTranspose2d(self.n_gen_features * 8, self.n_gen_features * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(self.n_gen_features * 4),
            nn.ReLU(True),
            # state size. (ngf*4) x 8 x 8
            nn.ConvTranspose2d(self.n_gen_features * 4, self.n_gen_features * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # state size. (ngf*2) x 16 x 16
            nn.ConvTranspose2d(self.n_gen_features * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(self.n_gen_features),
            nn.ReLU(True),
            # state size. (ngf) x 32 x 32
            nn.ConvTranspose2d(self.n_gen_features, self.nc, 4, 2, 1, bias=False),
            nn.Tanh()
            # state size. (nc) x 64 x 64
        )

    def forward(self, input):
        return self.main(input)

if __name__ == '__main__':
    import torch
    feature_extractor = FeatureExtractor(1, 3, 100, is_critic=False)
    feature_generator = Generator(1, 3, 100, 128)
    # x = torch.randn(1, 3, 64, 64)
    # y = feature_extractor(x)
    print("Feature Extractor: \n", feature_extractor)
    print("Feature Generator: \n", feature_generator)