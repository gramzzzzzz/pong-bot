import pygame
import random
import os
import json
import numpy as np
from collections import deque, namedtuple
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.losses import MSE
from keras.optimizers import Adam


PYGAME = True

EPSILON_FILE_LEFT = './pongAI_models/epsilon_file_left.json'
EPSILON_FILE_RIGHT = './pongAI_models/epsilon_file_right.json'
MODEL_FILE_LEFT = './pongAI_models/pong_left.h5'
MODEL_FILE_RIGHT = './pongAI_models/pong_right.h5'

SEED = 0
MEM_SIZE = 100_000
GAMMA_LEFT = 0.78
GAMMA_RIGHT = 0.78
ALPHA = 1e-3
MINIBATCH_SIZE = 128
TAU = 1e-3
E_DECAY = 0.99
E_MIN = 0.01
STATE_SIZE = 6
NUM_ACTIONS = 2
HIT = 1.5
MISS = -1.5
WITHIN_RANGE = 1.25
OUT_OF_RANGE = -1.5
WIN = 0
LOSE = 0
TRAIN_FREQUENCY = 5

# tf.random.set_seed(SEED)
# random.seed(SEED)


WIDTH, HEIGHT = 700, 500
if(PYGAME):
    pygame.init()
    WINDOW = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("pong")
    SCORE_FONT = pygame.font.SysFont("comicsans", 50)

FPS = 60
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
PADDLE_WIDTH = 15
PADDLE_HEIGHT = 100
RADIUS = 6
WINNING_SCORE = 10

class Paddle:
    COLOR = WHITE
    VEL = 9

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
        self.x_vel = self.MAX_VEL * random.choice([-1, 1])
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

def handlePaddleMvmnt(left, right, actionLeft,  actionRight):
    if actionLeft==0 and left.y-left.VEL >= 0:
        left.move(up=True)
    if actionLeft==1 and left.y+left.VEL+ left.height <= HEIGHT:
        left.move(up=False)

    if  actionRight==0 and right.y-right.VEL >= 0:
        right.move(up=True)
    if  actionRight==1 and right.y+right.VEL+ right.height <= HEIGHT:
        right.move(up=False)

def handleCollision(ball, left, right, rewardLeft, rewardRight):
    rewLeft, rewRight = rewardLeft, rewardRight

    doneLeft, doneRight = False, False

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

                rewLeft = HIT
                doneLeft = True
    else:
        if ball.y >= right.y and ball.y <= right.y+right.height:
            if ball.x + ball.radius >= right.x:
                ball.x_vel *= -1

                midY = right.y + right.height / 2
                diff = midY - ball.y
                reductionFactor = (right.height/2) / ball.MAX_VEL
                y_vel = diff / reductionFactor
                ball.y_vel = -y_vel

                rewRight = HIT
                doneRight = True
    return rewLeft, rewRight, doneLeft, doneRight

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
    if(PYGAME):
        clock = pygame.time.Clock()

    exp = namedtuple("exp", field_names=["state", "action", "reward", "next_state", "done"])
    memBufferLeft = deque(maxlen=MEM_SIZE)
    memBufferRight = deque(maxlen=MEM_SIZE)
    totalRewardLeft = 0
    totalRewardRight = 0
    qNetworkLeft, targetQNetworkLeft, optimizerLeft, epsilonLeft = createAgent(MODEL_FILE_LEFT, EPSILON_FILE_LEFT)
    qNetworkRight, targetQNetworkRight, optimizerRight, epsilonRight = createAgent(MODEL_FILE_RIGHT, EPSILON_FILE_RIGHT)

    optimizerLeft.build(qNetworkLeft.trainable_variables)
    optimizerRight.build(qNetworkRight.trainable_variables)

    leftPaddle = Paddle(10, (HEIGHT-PADDLE_HEIGHT)//2, PADDLE_WIDTH, PADDLE_HEIGHT)
    rightPaddle = Paddle(WIDTH-10-PADDLE_WIDTH, (HEIGHT-PADDLE_HEIGHT)//2, PADDLE_WIDTH, PADDLE_HEIGHT)

    ball = Ball(WIDTH//2, HEIGHT//2, RADIUS)

    leftScore = 0
    rightScore = 0
    
    steps = 0

    turn = 0

    state = [ball.x, ball.y, ball.x_vel, ball.y_vel, leftPaddle.y, rightPaddle.y]
    while run:
        if(PYGAME):
            clock.tick(FPS)
        rewardLeft = 0
        rewardRight = 0
        stateQN = np.expand_dims(state, axis=0)
        qValsLeft = qNetworkLeft(stateQN)
        qValsRight = qNetworkRight(stateQN)
        actionLeft = getAction(qValsLeft, epsilonLeft)
        actionRight = getAction(qValsRight, epsilonRight)

        won = False
        
        if(PYGAME):
            draw(WINDOW, [leftPaddle, rightPaddle], ball, leftScore, rightScore)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    run = False
                    break

        handlePaddleMvmnt(leftPaddle, rightPaddle, actionLeft, actionRight)
        
        ball.move()

        doneLeft = False
        doneRight = False

        if ball.y >= leftPaddle.y and ball.y <= leftPaddle.y + leftPaddle.height:
            rewardLeft = WITHIN_RANGE
        else:
            rewardLeft = OUT_OF_RANGE * (min(abs(ball.y-leftPaddle.y), abs(ball.y-(leftPaddle.y+leftPaddle.height))) / (HEIGHT - ball.radius - leftPaddle.height))
        if ball.y >= rightPaddle.y and ball.y <= rightPaddle.y + rightPaddle.height:
            rewardRight = WITHIN_RANGE
        else:
            rewardRight = OUT_OF_RANGE * (min(abs(ball.y-rightPaddle.y), abs(ball.y-(rightPaddle.y+rightPaddle.height))) / (HEIGHT - ball.radius - rightPaddle.height))

        rewardLeft, rewardRight, doneLeft, doneRight = handleCollision(ball, leftPaddle, rightPaddle, rewardLeft, rewardRight)

        if ball.x < 0:
            rightScore += 1
            rewardLeft = MISS
            doneLeft = True
            doneRight = True
            ball.reset()
        elif ball.x > WIDTH:
            leftScore += 1
            rewardRight = MISS
            doneRight = True
            doneLeft = True
            ball.reset()
        
        if leftScore >= WINNING_SCORE:
            won = True
            doneLeft = True
            doneRight = True
            rewardLeft = rewardLeft + WIN
            rewardRight = rewardRight + LOSE
            winTxt = "Left Player Wins!"
            ball.reset()
            leftPaddle.reset()
            rightPaddle.reset()
            leftScore = 0
            rightScore = 0 
        elif rightScore >= WINNING_SCORE:
            won = True
            doneLeft = True
            doneRight = True
            rewardRight = rewardRight + WIN
            rewardLeft = rewardLeft + LOSE
            winTxt = "Right Player Wins!"
            ball.reset()
            leftPaddle.reset()
            rightPaddle.reset()
            leftScore = 0
            rightScore = 0

        # print(rewardLeft, rewardRight)

        nextState = [ball.x, ball.y, ball.x_vel, ball.y_vel, leftPaddle.y, rightPaddle.y]
        memBufferLeft.append(exp(state, actionLeft, rewardLeft, nextState, int(doneLeft)))
        memBufferRight.append(exp(state, actionRight, rewardRight, nextState, int(doneRight)))

        state = nextState.copy()

        totalRewardLeft += rewardLeft
        totalRewardRight += rewardRight

        if(won):
            if(PYGAME):
                WINDOW.fill(BLACK)
                txt = SCORE_FONT.render(winTxt, 1, WHITE)
                WINDOW.blit(txt, (WIDTH//2 - txt.get_width()//2, HEIGHT//2))
                pygame.display.update()
                pygame.time.delay(2500)

            epsilonLeft = getNewEps(epsilonLeft)
            epsilonRight = getNewEps(epsilonRight)

            saveModel(qNetworkLeft, MODEL_FILE_LEFT, EPSILON_FILE_LEFT, epsilonLeft)
            saveModel(qNetworkRight, MODEL_FILE_RIGHT, EPSILON_FILE_RIGHT, epsilonRight)

            print("rewardLeft ==== ", totalRewardLeft)
            totalRewardLeft = 0
            print("rewardRight ==== ", totalRewardRight)
            print('+' * 20)
            totalRewardRight = 0

        if steps%TRAIN_FREQUENCY==0 and len(memBufferLeft) >= MINIBATCH_SIZE:

            # print(steps)
            # pygame.time.delay(5600)
            
            if turn == 0:
                experiences = getExperiences(memBufferLeft)
                agentLearn(experiences, GAMMA_LEFT, qNetworkLeft, targetQNetworkLeft, optimizerLeft)
                turn = 1
            else:
                experiences = getExperiences(memBufferRight)
                agentLearn(experiences, GAMMA_RIGHT, qNetworkRight, targetQNetworkRight, optimizerRight)
                turn = 0

        steps += 1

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
        targetWeights.assign((TAU * qNetWeights) + ((1.0 - TAU) * targetWeights))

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

def createAgent(modelFile, epsilonFile):
    if os.path.exists(modelFile):
        qNetwork = tf.keras.models.load_model(modelFile)
        targetQNetwork = tf.keras.models.load_model(modelFile)
        optimizer = Adam(learning_rate=ALPHA)
        print("Model Found!")
        if os.path.exists(epsilonFile):
            with open(epsilonFile, 'r') as f:
                epsilon = json.load(f)["epsilon"]
            print("Epsilon Found!")
        else:
            epsilon = 1.00
    else:
        qNetwork, targetQNetwork, optimizer = createNetworks()
        targetQNetwork.set_weights(qNetwork.get_weights())
        epsilon = 1.00
    return qNetwork, targetQNetwork, optimizer, epsilon

def saveModel(qNetwork, modelFile, epsilonFile, epsilon):
    qNetwork.save(modelFile)
    with open(epsilonFile, 'w') as f:
        json.dump({"epsilon": epsilon}, f)

if __name__ == '__main__':
    main()