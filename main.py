import pygame

pygame.init()

screen = pygame.display.set_mode((640, 360))
clock = pygame.time.Clock()
running = True
dt = 0
g = 500
jump_st = -300
vel_y = 0
vel_x = 0
friction = 5



player_pos = pygame.Vector2(screen.get_width() / 2, screen.get_height() / 2)

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
    
    screen.fill("purple")
    pygame.draw.circle(screen, "red", player_pos, 10)


    keys = pygame.key.get_pressed()

    #Salto
    if keys[pygame.K_w] and player_pos.y >= 340:
        vel_y = jump_st
    
    #movimiento_X
    if keys[pygame.K_a]: # and player_pos.y == 350:
        vel_x -= 300 * dt
    if keys[pygame.K_d]:  # and player_pos.y == 350:
        vel_x += 300 * dt
    
    #Reposición
    if keys[pygame.K_SPACE]:
        player_pos.y = 10
        vel_y = 0

    print(f"vel_y = {vel_y},vel_x = {vel_x},{player_pos}")

    #Aplicar Gravedad e Inercia
    vel_y += g * dt

    if vel_x > 0:
        vel_x -= friction * dt
    if vel_x < 0:
        vel_x += friction * dt
    if vel_x == 0:
        vel_x = 0
    
    player_pos.y += vel_y * dt
    player_pos.x += vel_x * dt

    #Limites para rebotar en la pantalla
    #VERTICAL

    if player_pos.y <= 9:
        player_pos.y = 10
        if vel_y < 0:  # Rebote en el techo (opcional, pero consistente)
            vel_y = -vel_y * 0.5
    if player_pos.y >= 350:
        player_pos.y = 350
        if vel_y > 0:  # Rebote en el suelo
            vel_y = -vel_y * 0.4  # Factor de rebote (0.5 = 50% de energía conservada)
            if abs(vel_y) < 5:  # Opcional: detiene si la velocidad es muy baja para evitar micro-rebotes
                vel_y = 0

   #HORIZONTAL
    if player_pos.x <=9:
        player_pos.x = 10
        if player_pos.x == 10 and vel_x < 0:
            vel_x = -(vel_x / 2)
    if player_pos.x >=631:
        player_pos.x = 630
        if player_pos.x == 630 and vel_x > 0:
            vel_x = -(vel_x / 2)


    pygame.display.flip()
    dt = clock.tick(60) / 1000

pygame.quit()