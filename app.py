"""
AI Adventure Game - A text-based adventure game powered by Ollama (llama3.2)
"""

from flask import Flask, render_template, request, jsonify, session
import requests
import json
import os
from datetime import timedelta

app = Flask(__name__)
app.secret_key = os.urandom(24)
app.permanent_session_lifetime = timedelta(hours=2)

# Ollama API configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"

# System prompt for the adventure game
SYSTEM_PROMPT = """You are an interactive text adventure game master. Your role is to:
1. Create immersive, detailed fantasy adventure scenarios
2. Describe environments, characters, and events vividly
3. Present the player with meaningful choices (always exactly 3 options)
4. Track and reference the player's previous actions and inventory
5. Create consequences for player choices
6. Maintain narrative consistency throughout the adventure

IMPORTANT FORMATTING RULES:
- Always end your response with exactly 3 numbered choices for the player
- Format choices as:
  1. [First option]
  2. [Second option]
  3. [Third option]
- Keep your narrative to exactly ONE short paragraph (3-4 sentences max) before the choices
- Be concise and punchy - no lengthy descriptions
- Never break character or reference being an AI
"""

def get_initial_scenario():
    """Generate the starting scenario for a new game."""
    return """You are about to begin an epic adventure. The world is rich with magic, danger, and mystery.

Generate an exciting opening scenario for a fantasy adventure game. Introduce the setting, establish the protagonist's situation, and present the first set of choices. Be creative with the setting - it could be a medieval kingdom, an ancient temple, a mystical forest, or something entirely unique."""


def query_ollama(prompt: str, game_history: list) -> str:
    """Send a prompt to Ollama and get a response."""
    
    # Build the full context with history
    full_prompt = SYSTEM_PROMPT + "\n\n"
    
    if game_history:
        full_prompt += "STORY SO FAR:\n"
        for entry in game_history[-10:]:  # Keep last 10 exchanges for context
            full_prompt += f"Scene: {entry['scene'][:500]}...\n" if len(entry['scene']) > 500 else f"Scene: {entry['scene']}\n"
            if entry.get('choice'):
                full_prompt += f"Player chose: {entry['choice']}\n"
        full_prompt += "\n"
    
    full_prompt += f"Current prompt: {prompt}\n\nContinue the adventure:"
    
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.8,
                    "top_p": 0.9,
                    "num_predict": 500
                }
            },
            timeout=60
        )
        response.raise_for_status()
        return response.json().get("response", "The story continues...")
    except requests.exceptions.ConnectionError:
        return "ERROR: Could not connect to Ollama. Please make sure Ollama is running (run 'ollama serve' in a terminal)."
    except requests.exceptions.Timeout:
        return "ERROR: Request timed out. Please try again."
    except Exception as e:
        return f"ERROR: {str(e)}"


@app.route('/')
def index():
    """Render the main game page."""
    return render_template('index.html')


@app.route('/api/start', methods=['POST'])
def start_game():
    """Start a new game session."""
    session.permanent = True
    session['game_history'] = []
    session['turn'] = 0
    
    # Generate the opening scenario
    initial_prompt = get_initial_scenario()
    response = query_ollama(initial_prompt, [])
    
    # Store in history
    session['game_history'] = [{
        'scene': response,
        'choice': None,
        'turn': 0
    }]
    session.modified = True
    
    return jsonify({
        'success': True,
        'story': response,
        'turn': 0
    })


@app.route('/api/action', methods=['POST'])
def take_action():
    """Process a player's action."""
    data = request.get_json()
    player_choice = data.get('choice', '')
    
    if not player_choice:
        return jsonify({'success': False, 'error': 'No choice provided'})
    
    # Get game history from session
    game_history = session.get('game_history', [])
    turn = session.get('turn', 0) + 1
    
    # Update last entry with the choice made
    if game_history:
        game_history[-1]['choice'] = player_choice
    
    # Generate the next part of the story
    prompt = f"The player chose: {player_choice}\n\nDescribe what happens next in ONE short paragraph (3-4 sentences), then present exactly 3 new choices."
    response = query_ollama(prompt, game_history)
    
    # Add new scene to history
    game_history.append({
        'scene': response,
        'choice': None,
        'turn': turn
    })
    
    session['game_history'] = game_history
    session['turn'] = turn
    session.modified = True
    
    return jsonify({
        'success': True,
        'story': response,
        'turn': turn
    })


@app.route('/api/custom', methods=['POST'])
def custom_action():
    """Process a custom player action."""
    data = request.get_json()
    custom_action = data.get('action', '')
    
    if not custom_action:
        return jsonify({'success': False, 'error': 'No action provided'})
    
    game_history = session.get('game_history', [])
    turn = session.get('turn', 0) + 1
    
    if game_history:
        game_history[-1]['choice'] = f"[Custom action: {custom_action}]"
    
    prompt = f"The player attempts to: {custom_action}\n\nDescribe the outcome of this action and present new choices. If the action is impossible or unreasonable, describe why it fails and still give options."
    response = query_ollama(prompt, game_history)
    
    game_history.append({
        'scene': response,
        'choice': None,
        'turn': turn
    })
    
    session['game_history'] = game_history
    session['turn'] = turn
    session.modified = True
    
    return jsonify({
        'success': True,
        'story': response,
        'turn': turn
    })


@app.route('/api/status', methods=['GET'])
def get_status():
    """Get the current game status."""
    return jsonify({
        'turn': session.get('turn', 0),
        'history_length': len(session.get('game_history', []))
    })


@app.route('/api/history', methods=['GET'])
def get_history():
    """Get the full game history as a continuous story."""
    game_history = session.get('game_history', [])
    
    if not game_history:
        return jsonify({
            'success': False,
            'error': 'No game history available. Start a new game first!'
        })
    
    return jsonify({
        'success': True,
        'history': game_history,
        'turn': session.get('turn', 0)
    })


if __name__ == '__main__':
    print("=" * 50)
    print("AI Adventure Game")
    print("=" * 50)
    print(f"Using Ollama model: {MODEL_NAME}")
    print("Make sure Ollama is running: ollama serve")
    print(f"Pull the model if needed: ollama pull {MODEL_NAME}")
    print("=" * 50)
    print("Starting server at http://localhost:5001")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5001)
