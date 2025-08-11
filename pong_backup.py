import pygame
import random
from collections import deque, namedtuple
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.losses import MSE
from keras.optimizers import Adam


SEED = 0
MEM_SIZE = 100_000
GAMMA = 0.995
ALPHA = 1e-3
MINIBATCH_SIZE = 128
TAU = 1e-3
E_DECAY = 0.995
E_MIN = 0.01
STATE_SIZE = 10
NUM_ACTIONS = 2

tf.random.set_seed(SEED)
random.seed(SEED)


WIDTH, HEIGHT = 700, 500
pygame.init()
WINDOW = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("pong")
FPS = 60
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
PADDLE_WIDTH = 15
PADDLE_HEIGHT = 100
RADIUS = 6
SCORE_FONT = pygame.font.SysFont("comicsans", 50)
WINNING_SCORE = 10

class Paddle:
    COLOR = WHITE
    VEL = 10

    def __init__(self, x, y, width, height):
        self.x = self.ogX = x
        self.y = self.ogY = y
        self.width = width
        self.height = height

    def draw(self, win):
        pygame.draw.rect(win, self.COLOR, (self.x, self.y, self.width, self.height))

    def move(self, up=True):
        if up:
            self.y -= self.VEL
        else:
            self.y += self.VEL

    def reset(self):
        self.x = self.ogX
        self.y = self.ogY

class Ball:
    MAX_VEL = 5
    COLOR = WHITE

    def __init__(self, x, y, radius):
        self.x = self.ogX = x
        self.y = self.ogY = y
        self.radius = radius
        self.x_vel = self.MAX_VEL
        self.y_vel = 0

    def draw(self, win):
        pygame.draw.circle(win, self.COLOR, (self.x, self.y), self.radius)

    def move(self):
        self.x += self.x_vel
        self.y += self.y_vel

    def reset(self):
        self.x = self.ogX
        self.y = self.ogY
        self.y_vel = 0
        self.x_vel *= -1

def handlePaddleMvmnt(keys, left, right):
    if keys[pygame.K_w] and left.y-left.VEL >= 0:
        left.move(up=True)
    if keys[pygame.K_s] and left.y+left.VEL+ left.height <= HEIGHT:
        left.move(up=False)

    if keys[pygame.K_PAGEUP] and right.y-right.VEL >= 0:
        right.move(up=True)
    if keys[pygame.K_PAGEDOWN] and right.y+right.VEL+ right.height <= HEIGHT:
        right.move(up=False)

def handleCollision(ball, left, right):
    if ball.y + ball.radius >= HEIGHT or ball.y - ball.radius <= 0:
        ball.y_vel *= -1

    if ball.x_vel < 0:
        if ball.y >= left.y and ball.y <= left.y + left.height:
            if ball.x - ball.radius <= left.x + left.width:
                ball.x_vel *= -1

                midY = left.y + left.height / 2
                diff = midY - ball.y
                reductionFactor = (left.height/2) / ball.MAX_VEL
                y_vel = diff / reductionFactor
                ball.y_vel = -y_vel
    else:
        if ball.y >= right.y and ball.y <= right.y+right.height:
            if ball.x + ball.radius >= right.x:
                ball.x_vel *= -1

                midY = right.y + right.height / 2
                diff = midY - ball.y
                reductionFactor = (right.height/2) / ball.MAX_VEL
                y_vel = diff / reductionFactor
                ball.y_vel = -y_vel

def draw(window, paddles, ball, leftScore, rightScore):
    window.fill(BLACK)

    leftScoreTxt = SCORE_FONT.render(f"{leftScore}", 1, WHITE)
    rightScoreTxt = SCORE_FONT.render(f"{rightScore}", 1, WHITE)

    window.blit(leftScoreTxt, (WIDTH//4 - leftScoreTxt.get_width()//2, 20))
    window.blit(rightScoreTxt, (WIDTH * 3//4 - rightScoreTxt.get_width()//2, 20))

    for p in paddles:
        p.draw(window)

    for i in range(10, HEIGHT, HEIGHT//20):
        if(i%2==1):
            continue
        pygame.draw.rect(window, WHITE, (WIDTH//2-5, i, 10, HEIGHT//20))

    ball.draw(window)

    pygame.display.update()

def main():
    run = True
    clock = pygame.time.Clock()

    leftPaddle = Paddle(10, (HEIGHT-PADDLE_HEIGHT)//2, PADDLE_WIDTH, PADDLE_HEIGHT)
    rightPaddle = Paddle(WIDTH-10-PADDLE_WIDTH, (HEIGHT-PADDLE_HEIGHT)//2, PADDLE_WIDTH, PADDLE_HEIGHT)

    ball = Ball(WIDTH//2, HEIGHT//2, RADIUS)

    leftScore = 0
    rightScore = 0

    while run:
        clock.tick(FPS)
        won = False
        draw(WINDOW, [leftPaddle, rightPaddle], ball, leftScore, rightScore)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
                break

        keys = pygame.key.get_pressed()
        handlePaddleMvmnt(keys, leftPaddle, rightPaddle)
        
        ball.move()
        handleCollision(ball, leftPaddle, rightPaddle)

        if ball.x < 0:
            rightScore += 1
            ball.reset()
        elif ball.x > WIDTH:
            leftScore += 1
            ball.reset()

        if leftScore >= WINNING_SCORE:
            won = True
            winTxt = "Left Player Wins!"
        elif rightScore >= WINNING_SCORE:
            won = True
            winTxt = "Right Player Wins!"

        if won:
            WINDOW.fill(BLACK)
            txt = SCORE_FONT.render(winTxt, 1, WHITE)
            WINDOW.blit(txt, (WIDTH//2 - txt.get_width()//2, HEIGHT//2))

            pygame.display.update()
            pygame.time.delay(500)
            ball.reset()
            leftPaddle.reset()
            rightPaddle.reset()
            leftScore = 0
            rightScore = 0 

    pygame.quit()


def createNetworks():
    qNetwork = Sequential([
        Input(shape=STATE_SIZE),                      
        Dense(units=64, activation='relu'),            
        Dense(units=64, activation='relu'),            
        Dense(units=NUM_ACTIONS, activation='linear'),
    ])

    targetQNetwork = Sequential([
        Input(shape=STATE_SIZE),                      
        Dense(units=64, activation='relu'),            
        Dense(units=64, activation='relu'),            
        Dense(units=NUM_ACTIONS, activation='linear'),
    ])

    optimizer = Adam(learning_rate=ALPHA)

    return qNetwork, targetQNetwork, optimizer

if __name__ == '__main__':
    main()