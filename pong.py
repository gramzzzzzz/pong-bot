import pygame
import random
import os
import json
import numpy as np
from collections import deque, namedtuple
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.losses import MSE
from keras.optimizers import Adam


EPSILON_FILE = './pong/epsilon_file.json'

SEED = 0
MEM_SIZE = 100_000
GAMMA = 0.375
ALPHA = 1e-3
MINIBATCH_SIZE = 256
TAU = 1e-3
E_DECAY = 0.9
E_MIN = 0.01
STATE_SIZE = 8
NUM_ACTIONS = 2
WIN = 10
LOSE = -10
LEFT_BOUNCE = 8.5
LEFT_MISS = -9
RIGHT_BOUNCE = -4
RIGHT_MISS = 7.5
ALIVE = 5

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
    VEL = 7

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

def handlePaddleMvmnt(keys, left, right, action, ball):
    if action==0 and left.y-left.VEL >= 0:
        left.move(up=True)
    if action==1 and left.y+left.VEL+ left.height <= HEIGHT:
        left.move(up=False)

    # if keys[pygame.K_PAGEUP] and right.y-right.VEL >= 0:
    #     right.move(up=True)
    # if keys[pygame.K_PAGEDOWN] and right.y+right.VEL+ right.height <= HEIGHT:
    #     right.move(up=False)

    # # if(right.y >= 0 and right.y + right.height <= HEIGHT):
    right.y = ball.y

def handleCollision(ball, left, right, reward):
    rew = reward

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

                rew = LEFT_BOUNCE
    else:
        if ball.y >= right.y and ball.y <= right.y+right.height:
            if ball.x + ball.radius >= right.x:
                ball.x_vel *= -1

                midY = right.y + right.height / 2
                diff = midY - ball.y
                reductionFactor = (right.height/2) / ball.MAX_VEL
                y_vel = diff / reductionFactor
                ball.y_vel = -y_vel

                rew = RIGHT_BOUNCE
    return rew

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

    exp = namedtuple("exp", field_names=["state", "action", "reward", "next_state", "done"])
    epsilon = 1.00
    memBuffer = deque(maxlen=MEM_SIZE)
    totalReward = 0

    model_file = './pong/pong.h5'
    if os.path.exists(model_file):
        qNetwork = tf.keras.models.load_model(model_file)
        targetQNetwork = tf.keras.models.load_model(model_file)
        optimizer = Adam(learning_rate=ALPHA)
        with open(EPSILON_FILE, 'r') as f:
            epsilon = json.load(f)["epsilon"]
    else:
        qNetwork, targetQNetwork, optimizer = createNetworks()
        targetQNetwork.set_weights(qNetwork.get_weights())


    leftPaddle = Paddle(10, (HEIGHT-PADDLE_HEIGHT)//2, PADDLE_WIDTH, PADDLE_HEIGHT)
    rightPaddle = Paddle(WIDTH-10-PADDLE_WIDTH, (HEIGHT-PADDLE_HEIGHT)//2, PADDLE_WIDTH, PADDLE_HEIGHT)

    ball = Ball(WIDTH//2, HEIGHT//2, RADIUS)

    leftScore = 0
    rightScore = 0

    state = [ball.x, ball.y, ball.x_vel, ball.y_vel, leftPaddle.y, rightPaddle.y, leftScore, rightScore]

    while run:
        clock.tick(FPS)

        reward = 0
        stateQN = np.expand_dims(state, axis=0)
        qVals = qNetwork(stateQN)
        action = getAction(qVals, epsilon)

        won = False
        draw(WINDOW, [leftPaddle, rightPaddle], ball, leftScore, rightScore)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
                break

        keys = pygame.key.get_pressed()
        handlePaddleMvmnt(keys, leftPaddle, rightPaddle, action, ball)
        
        ball.move()
        reward += handleCollision(ball, leftPaddle, rightPaddle, reward)

        if ball.x < 0:
            rightScore += 1
            reward += LEFT_MISS
            ball.reset()
        elif ball.x > WIDTH:
            leftScore += 1
            reward += RIGHT_MISS
            ball.reset()

        if leftScore >= WINNING_SCORE:
            won = True
            reward += WIN
            reward += (leftScore - rightScore)
            winTxt = "Left Player Wins!"
            ball.reset()
            leftPaddle.reset()
            rightPaddle.reset()
            leftScore = 0
            rightScore = 0 
        elif rightScore >= WINNING_SCORE:
            won = True
            reward += LOSE
            reward += (leftScore - rightScore)
            winTxt = "Right Player Wins!"
            ball.reset()
            leftPaddle.reset()
            rightPaddle.reset()
            leftScore = 0
            rightScore = 0


        nextState = [ball.x, ball.y, ball.x_vel, ball.y_vel, leftPaddle.y, rightPaddle.y, leftScore, rightScore]
        memBuffer.append(exp(state, action, reward, nextState, int(won)))

        state = nextState.copy()

        totalReward += reward

        if won or not run:
            WINDOW.fill(BLACK)
            txt = SCORE_FONT.render(winTxt, 1, WHITE)
            WINDOW.blit(txt, (WIDTH//2 - txt.get_width()//2, HEIGHT//2))
            pygame.display.update()
            pygame.time.delay(2500)

            experiences = getExperiences(memBuffer)
            agentLearn(experiences, GAMMA, qNetwork, targetQNetwork, optimizer)
            
            print("reward ==== ", totalReward)
            totalReward = 0
            reward = 0

            epsilon = getNewEps(epsilon)

            qNetwork.save('./pong/pong.h5')
            with open(EPSILON_FILE, 'w') as f:
                json.dump({"epsilon": epsilon}, f)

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

def computeLosses(exps, gamma, qNet, targetQNet):
    states, actions, rewards, nextStates, done = exps
    maxQSA = tf.reduce_max(targetQNet(nextStates), axis=-1)
    targets = rewards + (gamma * (1-done) * maxQSA)
    qVals = qNet(states)
    qVals = tf.gather_nd(qVals, tf.stack([tf.range(qVals.shape[0]), tf.cast(actions, tf.int32)], axis=1))
    return MSE(targets, qVals)

@tf.function
def agentLearn(exps, gamma, qNet, targetQNet, optimizer):
    with tf.GradientTape() as tape:
        losses = computeLosses(exps, gamma, qNet, targetQNet)
    gradients = tape.gradient(losses, qNet.trainable_variables)
    optimizer.apply_gradients(zip(gradients, qNet.trainable_variables))

    for targetWeights, qNetWeights in zip(targetQNet.weights, qNet.weights):
        targetWeights.assign((TAU * qNetWeights) + ((1 - TAU) * targetWeights))

def getAction(pred, epsilon=0):
    if random.random() > epsilon:
        return np.argmax(pred.numpy()[0])
    else:
        return random.choice(np.arange(NUM_ACTIONS))
    
def getExperiences(memory_buffer):
    experiences = random.sample(memory_buffer, k=MINIBATCH_SIZE)
    states = tf.convert_to_tensor(np.array([e.state for e in experiences if e is not None]),dtype=tf.float32)
    actions = tf.convert_to_tensor(np.array([e.action for e in experiences if e is not None]), dtype=tf.float32)
    rewards = tf.convert_to_tensor(np.array([e.reward for e in experiences if e is not None]), dtype=tf.float32)
    next_states = tf.convert_to_tensor(np.array([e.next_state for e in experiences if e is not None]),dtype=tf.float32)
    done_vals = tf.convert_to_tensor(np.array([e.done for e in experiences if e is not None]).astype(np.uint8),
                                     dtype=tf.float32)
    return (states, actions, rewards, next_states, done_vals)

def getNewEps(epsilon):
    return max(E_MIN, E_DECAY*epsilon)

if __name__ == '__main__':
    main()