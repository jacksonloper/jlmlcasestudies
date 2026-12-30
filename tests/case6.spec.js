import { test, expect } from '@playwright/test';

test.describe('Case Study 6', () => {
  test('arena plays a full game and scores territory', async ({ page }) => {
    await page.goto('/case6');
    await expect(page.locator('h1')).toContainText('Colour Wars');
    await page.getByRole('button', { name: 'Skip to end' }).click();
    await expect(page.getByText('Turn 16000 / 16000')).toBeVisible();
    const red = Number((await page.getByTestId('red-score').textContent()).replace('Red ', ''));
    const blue = Number((await page.getByTestId('blue-score').textContent()).replace('Blue ', ''));
    expect(red + blue).toBeGreaterThan(0);
    expect(red + blue).toBeLessThanOrEqual(1600);
  });

  test('a custom robot can be compiled and selected', async ({ page }) => {
    await page.goto('/case6');
    await page.getByRole('button', { name: 'Compile' }).click();
    await page.locator('select').first().selectOption('custom');
    await page.getByRole('button', { name: 'Skip to end' }).click();
    await expect(page.getByText('Turn 16000 / 16000')).toBeVisible();
  });
});

test.describe('Case Study 6 battle links', () => {
  const side = (code) => 'code:' + Buffer.from(code, 'utf8').toString('base64url');
  const stripe = 'if (cells[7] === 0 && who[7] !== 2) return 4;\nif (cells[13] < 3 && who[13] === 0) return 1;\nif (cells[13] >= 3) return 9;\nreturn r % 4;\n';

  test('a link to built-in robots sets up the battle at once', async ({ page }) => {
    await page.goto('/case6#red=pair&blue=learned2&seed=7');
    await expect(page.locator('select').first()).toHaveValue('pair');
    await expect(page.locator('select').nth(1)).toHaveValue('learned2');
    await expect(page.getByTestId('linked-robots')).toHaveCount(0);
    await page.getByRole('button', { name: 'Skip to end' }).click();
    await expect(page.getByText('Turn 16000 / 16000')).toBeVisible();
  });

  test('robot code in a link runs only after the visitor loads it', async ({ page }) => {
    await page.goto(`/case6#red=${side(stripe)}&blue=pair&seed=1`);
    await expect(page.getByTestId('linked-robots')).toContainText('robot code for Red');
    await expect(page.locator('select').first()).toHaveValue('warden'); // not loaded yet
    await page.getByRole('button', { name: 'Load the linked robots' }).click();
    await expect(page.locator('select').first()).toHaveValue('link-red');
    await expect(page.locator('select').nth(1)).toHaveValue('pair');
    await page.getByRole('button', { name: 'Skip to end' }).click();
    // The same game as `node case6/scripts/duel.mjs --red <stripe> --blue pair --seed 1`.
    await expect(page.getByTestId('red-score')).toHaveText('Red 83');
    await expect(page.getByTestId('blue-score')).toHaveText('Blue 1355');
  });

  test('"Link to this battle" round-trips a custom robot', async ({ page }) => {
    await page.goto('/case6');
    await page.getByRole('button', { name: 'Compile' }).click();
    await page.locator('select').first().selectOption('custom');
    await page.getByRole('button', { name: 'Link to this battle' }).click();
    const url = await page.getByLabel('Link to this battle').inputValue();
    expect(url).toContain('#red=code:');
    await page.goto('about:blank');
    await page.goto(url);
    await expect(page.getByTestId('linked-robots')).toBeVisible();
  });
});
