import math, pygame

class UIElement:
    def __init__(self, rect:pygame.Rect = pygame.rect.Rect(0, 0, 0, 0)):
        self.interactable = True
        self.mouse_down_inside = False
        self.rect = rect
    
    def detect_click(self:object, events):
        """Returns True only if user clicked (pressed + released) inside the rect."""
        clicked = False
        for event in events:
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self.mouse_down_inside = self.rect.collidepoint(event.pos)

            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if self.mouse_down_inside and self.rect.collidepoint(event.pos):
                    clicked = True
                self.mouse_down_inside = False
        return clicked

class Button:
    def __init__(self, x, y, w, h, color, colors):
        self.rect = pygame.rect.Rect(x, y, w, h)
        self.colors = colors
        self.color = self.colors[color]
        self.has_been_pressed = False
        self.state = 0

    def draw(self, surface):
        pygame.draw.rect(surface=surface, rect=self.rect, color=self.color, border_radius=15)

    def is_clicked(self, mouse_pos, mouse_pressed):
        if self.rect.collidepoint(mouse_pos):
            self.state = 1
            self.color = self.colors["light"]
            
            if mouse_pressed:
                self.state = 2      
                self.has_been_pressed = True
                self.color = self.colors["pressed"]
            
            elif self.has_been_pressed and not mouse_pressed:
                self.has_been_pressed = False
                return True
            return False
        else:
            self.state = 0
            self.has_been_pressed = False
            self.color = self.colors["dark"]
            return False

class Pixel:
    def __init__(self, x_pos, y_pos, size, brightness):
        self.rect = pygame.rect.Rect(x_pos, y_pos, size, size)
        self.brightness = brightness
        self.color = (brightness, brightness, brightness)
        self.was_painted = False

    def get_state(self, mouse_pos, mouse_pressed):
        if not mouse_pressed:
            return

        brush_radius = 50
        inner_brush = 20
        sigma = 20

        dx = mouse_pos[0] - self.rect.centerx
        dy = mouse_pos[1] - self.rect.centery

        distance_squared = dx**2 + dy**2

        if distance_squared < inner_brush ** 2:
            brightness = 255
            self.brightness = max(self.brightness, brightness)
            self.was_painted = True

        elif distance_squared < brush_radius**2:
            brightness = int(
                255 * math.exp(-distance_squared / (2 * sigma**2))
            )

            self.brightness = max(self.brightness, brightness)
            self.was_painted = True
        
        # If the pixel is too far away and hasn't been painted yet it is set to black
        elif not self.was_painted:
            self.brightness = 0

        self.update()

    def update(self):
        self.color = (self.brightness, self.brightness, self.brightness)

    def draw(self, surface, mouse_pos, mouse_pressed):
        self.get_state(mouse_pos=mouse_pos, mouse_pressed=mouse_pressed)
        pygame.draw.rect(surface=surface, rect=self.rect, color=self.color)

    def get_brightness(self):
        return self.brightness / 255

    def set_brightness(self, brightness:int=0):
        """Takes an int between 0 and 255 and sets it as pixels brigtness value."""
        if brightness < 0 or brightness > 255:
            return
        
        self.brightness = int(brightness)

class Canvas:
    def __init__(self, size, pixel_size, start_x, start_y):
        self.canvas = []
        self.border = pygame.rect.Rect(15, 15, 570, 570)
        self.colors = {"grey": (150, 150, 150)}
        for i in range(size):
            row = []
            for j in range(size):
                brightness = 0
                pixel = Pixel(start_x + pixel_size * j, start_y + pixel_size * i, pixel_size, brightness=brightness)
                row.append(pixel)
            self.canvas.append(row)

    def draw(self, surface, mouse_pos, mouse_pressed):
        for row in self.canvas:
            for pixel in row:
                pixel.draw(surface=surface, mouse_pos=mouse_pos, mouse_pressed=mouse_pressed)
        pygame.draw.rect(surface, self.colors["grey"], self.border, width=5, border_radius=15)

    def clear(self):
        for row in self.canvas:
            for pixel in row:
                pixel.set_brightness(0)
                pixel.update()

    def get_pixel_values(self):
        """Returns a list containing each pixel's brightness, from left to right, top to bottom."""
        values = []
        for row in self.canvas:
            for pixel in row:
                values.append(pixel.get_brightness())
        return values

class DropdownMenu(UIElement):
    def __init__(self, pos_tuple: tuple[int, int], dimentions:tuple[int, int], items:list):
        super().__init__(pygame.rect.Rect(pos_tuple[0], pos_tuple[1], dimentions[0], dimentions[1]))
        self.position = pos_tuple
        self.dimentions = dimentions
        self.original_items = list(items)
        self.items = list(self.original_items)
        self.items_texts = []
        self.row_height = 30 # How high is each row
        self.item_width_limit = self.dimentions[0] - 20 # In pixels
        self.rect_border_width = 5
        self.highlited_item = 0
        self.base_rect = pygame.rect.Rect(self.position[0], self.position[1], self.dimentions[0], self.dimentions[1]) # This one is what is always drawn
        self.rect = self.base_rect # This one is for collisions
        self.selection_rect = pygame.rect.Rect(self.position[0], self.position[1] + self.dimentions[1] - self.rect_border_width, self.dimentions[0], len(items) * self.row_height + 2 * self.rect_border_width)
        self.highlited_rect = pygame.rect.Rect(self.position[0], self.position[1] + self.dimentions[1] + self.highlited_item * self.row_height, self.dimentions[0], self.row_height)
        self.is_anything_highlited = True
        self.is_focused = False
        self.colors = {"main": (90, 160, 70), "grey_dark": (70, 70, 70), "grey_middle": (150, 150, 150)}
        self.color = self.colors["main"]
        self.selected_item = ""
        self.selection_text = "Select a model"
        self.last_highlited_change_made_by = "" # For when we handle confirming selection
        self.font = pygame.font.Font(size=30)
        self.items.sort()
        self.limit_item_length()
        self.create_texts()

    def draw(self:object, screen:pygame.surface.Surface, events):
        self.get_active(events)

        #If the dropdown isn't focused, draw all corners rounded, and don't display selection rectangle
        if not self.is_focused:
            pygame.draw.rect(screen, self.color, self.base_rect, self.rect_border_width, 25)
            self.items_texts[0].draw(screen)
            return
        
        # Otherwise draw the whole dropdown with all the elements
        pygame.draw.rect(screen, self.color, self.base_rect, self.rect_border_width, 0, 25, 25, 0, 0)
        pygame.draw.rect(screen, self.colors["grey_dark"], self.selection_rect, 0, 0, 0, 0, 25, 25)
        
        if self.is_anything_highlited:
            if self.highlited_item != len(self.items) - 1:
                pygame.draw.rect(screen, self.colors["grey_middle"], self.highlited_rect)
            else:
                pygame.draw.rect(screen, self.colors["grey_middle"], self.highlited_rect, 0, 0, 0, 0, 25, 25)
        pygame.draw.rect(screen, self.colors["main"], self.selection_rect, self.rect_border_width, 0, 0, 0, 25, 25)
        
        for text in self.items_texts:
            text.draw(screen)

    def handle_highliting(self:object, events:list):
        if not self.is_focused:
            return
        
        mouse_moved = False
        enter_pressed = False

        # If we press arrow up or arrow down, we should move highlited_rect in the appropriate direction
        for event in events:
            if event.type == pygame.MOUSEMOTION:
                mouse_moved = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_DOWN or event.key == pygame.K_s:
                    self.highlited_item += 1
                    self.last_highlited_change_made_by = "keyboard"
                elif event.key == pygame.K_UP or event.key == pygame.K_w:
                    self.highlited_item -= 1
                    self.last_highlited_change_made_by = "keyboard"
                elif event.key == pygame.K_RETURN:
                    enter_pressed = True

        # If we move mouse up or down, we should change highlited item! (if we are on top dropdown menu!)
        mouse_pos = pygame.mouse.get_pos()
        if self.selection_rect.collidepoint(mouse_pos) and mouse_moved:
            if mouse_pos[1] < self.highlited_rect.top:
                self.highlited_item -= 1
            elif mouse_pos[1] > self.highlited_rect.bottom:
                self.highlited_item += 1
            self.last_highlited_change_made_by = "mouse"

        # We make sure that index for highlited item is reasonable
        if self.highlited_item >= len(self.items):
            self.highlited_item = len(self.items) - 1
        elif self.highlited_item < 0:
            self.highlited_item = 0

        self.highlited_rect.top = self.position[1] + self.dimentions[1] + self.highlited_item * self.row_height
        self.handle_confirming_selection(pygame.mouse.get_pressed()[0], enter_pressed)

    def handle_confirming_selection(self:object, mouse_down:bool, enter_pressed:bool):
        if (self.last_highlited_change_made_by == "mouse" and mouse_down and pygame.MOUSEBUTTONDOWN) or (self.last_highlited_change_made_by == "keyboard" and enter_pressed):
            self.is_focused = False
            self.selected_item = self.original_items[self.highlited_item]
            self.items_texts[0].text = self.items[self.highlited_item]
            self.items_texts[0].update()
            self.set_active(False)

    def get_active(self:object, events):
        mouse_pos = pygame.mouse.get_pos()

        if super().detect_click(events):
            self.set_active(True)
            return
        
        if not self.rect.collidepoint(mouse_pos) and pygame.mouse.get_pressed()[0]:
            self.set_active(False)
    
    def set_active(self:object, active_check:bool):
        if active_check:
            self.rect = pygame.rect.Rect(self.base_rect.x, self.base_rect.y, self.base_rect.width, self.base_rect.height + self.selection_rect.height)
            self.color = self.colors["main"]
            self.is_focused = True
        else:
            self.rect = self.base_rect
            self.color = self.colors["grey_dark"]
            self.is_focused = False

    def create_texts(self:object):
        """Create text objects for all the items in the dropdown."""
        self.items_texts.append(Text(self.selection_text, "white", self.font, (self.position[0] + 25, self.position[1] + 25), False))

        for i in range(len(self.items)):
            self.items_texts.append(Text(self.items[i], "white", self.font, (self.position[0] + 25, self.position[1] + self.dimentions[1] + self.rect_border_width + self.row_height * i), False))

    def get_selection(self:object):
        return self.selected_item

    def limit_item_length(self:object):
        """Edit items texts so that if they are too long, they get shortened by getting ... at the end"""
        
        # For each element in the list of items we check if the name length is too big
        for i in range(len(self.items)):
            current_str = ""
            for letter in self.items[i]:
                current_str += letter

                # If it is, then we simply remove what we have added of too much and replace it with "..."
                if self.font.size(current_str)[0] > self.item_width_limit:
                    current_str = current_str[:-4]
                    current_str += "..."
                    self.items[i] = current_str
                    break

class Text(UIElement):
    def __init__(self:object, text: str, color:str, font: str, position: tuple[int, int], center_position:bool = True):
        """
        Create a text object.
        Args:
            text (str): The text string to render.
            color (str): The color key for text to use from the colors dictionary.
            font (str): The font key to use from the fonts dictionary.
            position (tuple[int, int]): Center position for the text.
            center_position (bool): If given coordinates should be the position of the center of text. (Otherwise it's position of topleft corner).
        """
        super().__init__()
        self.text = text
        self.colors = {"white": (255, 255, 255)}
        self.color = self.colors[color]
        self.font = font
        self.pos = position
        self.center_position = center_position
        self.surface = self.font.render(self.text, True, self.color)
        if self.center_position:
            self.rect = self.surface.get_rect(center = self.pos)
        else:
            self.rect = self.surface.get_rect(topleft = self.pos)

    def draw(self:object, surface:pygame.Surface):
        """Draws text on the screen"""
        surface.blit(self.surface, self.rect)

    def update(self:object, max_width:int = 0, font:str = "notification"):
        """Updates text and re-renders its surface"""
        self.surface = self.font.render(self.text, True, self.color)
        
        self.wrap(max_width, font)

        #Splits lines based on \n char and renders all lines into 1 surface
        lines = self.text.splitlines()
        rendered_lines = []
        for line in lines:
            rendered_lines.append(self.font.render(line, True, self.color))

        text_width, text_height = 0, 0
        for line in rendered_lines:
            text_height += line.get_height()
            text_width = max(text_width, line.get_width())

        self.surface = pygame.Surface((text_width, text_height), pygame.SRCALPHA)

        y = 0
        for line in rendered_lines:
            self.surface.blit(line, (0, y))
            y += line.get_height()

        if self.center_position:
            self.rect = self.surface.get_rect(center = self.pos)
        else:
            self.rect = self.surface.get_rect(topleft = self.pos)
    
    def wrap(self:object, max_width:int = 0, font:str = "notification"):
        if max_width == 0:
            return

        words = self.text.split()
        self.text = words[0]
        current_line_width = 0
        space_width = self.font.size(" ")[0]
        words
        for word in words[1:]:
            word_width = self.font.size(word)[0]
            if current_line_width + word_width + space_width <= max_width:
                self.text = self.text + " " + word
                lines = self.text.split("\n")
                current_line_width = self.font.size(lines[len(lines) - 1])[0]
            else:
                self.text = self.text + "\n" + word
                current_line_width = 0