import os
import sys
import json
import argparse
from typing import Dict, List
from tqdm import tqdm
from collections import defaultdict
from openai import OpenAI


# OpenAI API Key (set here or use environment variable)
OPENAI_API_KEY = "your-api-key-here"


def parse_args():
    parser = argparse.ArgumentParser(description='Generate user/item profiles')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='dataset directory (e.g., ./data/toys)')
    parser.add_argument('--model', type=str, default='gpt-4o-mini',
                        help='OpenAI model (default: gpt-4o-mini)')
    return parser.parse_args()


def generate_user_profiles(data: List[Dict], client: OpenAI, model: str) -> List[Dict]:
    """Generate profiles for users based on their reviews."""
    print(f"Generating {len(data)} user profiles...")

    for i, sample in enumerate(tqdm(data, desc='User profiles')):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Use one short sentence: 'The user prefers xxx.'"},
                    {"role": "user", "content": f"A user wrote: \"{sample['explanation']}\". Explain their preference."}
                ],
                temperature=0.6,
                top_p=0.9,
                max_tokens=100
            )

            content = response.choices[0].message.content.strip()
            if not content.startswith('The user prefers'):
                content = f"The user prefers {content}"
            data[i]['description'] = content

        except Exception as e:
            data[i]['description'] = f"User {sample['user']} has various preferences"
            print(f"Error processing user {sample['user']}: {e}")

    return data


def generate_item_profiles(data: List[Dict], client: OpenAI, model: str) -> List[Dict]:
    """Generate profiles for items based on their reviews."""
    print(f"Generating {len(data)} item profiles...")

    for i, sample in enumerate(tqdm(data, desc='Item profiles')):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Use one short sentence: 'The item attributes are xxx.'"},
                    {"role": "user", "content": f"An item received: \"{sample['explanation']}\". Explain its attributes."}
                ],
                temperature=0.6,
                top_p=0.9,
                max_tokens=100
            )

            content = response.choices[0].message.content.strip()
            if not content.startswith('The item attributes are'):
                content = f"The item attributes are {content}"
            data[i]['description'] = content

        except Exception as e:
            data[i]['description'] = f"Item {sample['item']} has various features"
            print(f"Error processing item {sample['item']}: {e}")

    return data


def prepare_data(explanation_data: Dict):
    """Collect reviews by user and item from train split."""
    user_reviews = defaultdict(list)
    item_reviews = defaultdict(list)

    for record in explanation_data['train']:
        user_reviews[record['user']].append(record['explanation'])
        item_reviews[record['item']].append(record['explanation'])

    user_data = [{'user': uid, 'explanation': ' '.join(reviews)}
                 for uid, reviews in user_reviews.items()]
    item_data = [{'item': iid, 'explanation': ' '.join(reviews)}
                 for iid, reviews in item_reviews.items()]

    return user_data, item_data


def main():
    args = parse_args()

    # Setup paths
    data_dir = os.path.abspath(args.data_dir)
    explanation_file = os.path.join(data_dir, 'explanation.json')
    output_file = os.path.join(data_dir, 'user_item_profile.json')

    # Get API key
    if not OPENAI_API_KEY:
        print("Error: Set OPENAI_API_KEY at line 12 of this script", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(explanation_file):
        print(f"Error: {explanation_file} not found", file=sys.stderr)
        sys.exit(1)

    # Load data
    print(f"Loading {explanation_file}...")
    with open(explanation_file, 'r') as f:
        data = json.load(f)

    # Prepare data
    user_data, item_data = prepare_data(data)
    print(f"Prepared {len(user_data)} users, {len(item_data)} items from train split")

    # Generate profiles
    client = OpenAI(api_key=OPENAI_API_KEY)
    user_profiles = generate_user_profiles(user_data, client, args.model)
    item_profiles = generate_item_profiles(item_data, client, args.model)

    # Save results
    output_data = {
        'user_description': user_profiles,
        'item_description': item_profiles
    }

    print(f"Saving to {output_file}...")
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"Done! Generated {len(user_profiles)} user + {len(item_profiles)} item profiles")


if __name__ == "__main__":
    main()
