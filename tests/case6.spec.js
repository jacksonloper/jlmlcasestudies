import { test, expect } from '@playwright/test';

test.describe('Case Study 6', () => {
  test('arena plays a full game and scores the largest regions', async ({ page }) => {
    await page.goto('/case6');
    await expect(page.locator('h1')).toContainText('Colour Wars');
    await page.getByRole('button', { name: 'Skip to end' }).click();
    await expect(page.getByText('Turn 6000 / 6000')).toBeVisible();
    const red = parseInt((await page.getByTestId('red-score').textContent()).replace('Red ', ''), 10);
    const blue = parseInt((await page.getByTestId('blue-score').textContent()).replace('Blue ', ''), 10);
    expect(red + blue).toBeGreaterThan(0);
    expect(red + blue).toBeLessThanOrEqual(1600);
  });

  test('a custom robot can be compiled and selected', async ({ page }) => {
    await page.goto('/case6');
    await page.getByRole('button', { name: 'Compile' }).click();
    await page.locator('select').first().selectOption('custom');
    await page.getByRole('button', { name: 'Skip to end' }).click();
    await expect(page.getByText('Turn 6000 / 6000')).toBeVisible();
  });
});

test.describe('Case Study 6 battle links', () => {
  const side = (code) => 'code:' + Buffer.from(code, 'utf8').toString('base64url');
  const east = 'out[0] = (nums[11] + 1) % 6;\nif (who[13] === 0) return 1;\nreturn r % 2 ? 0 : 2;\n';

  test('a link to built-in robots sets up the battle at once', async ({ page }) => {
    await page.goto('/case6#red=mender&blue=lancer&seed=7');
    await expect(page.locator('select').first()).toHaveValue('mender');
    await expect(page.locator('select').nth(1)).toHaveValue('lancer');
    await expect(page.getByTestId('linked-robots')).toHaveCount(0);
    await page.getByRole('button', { name: 'Skip to end' }).click();
    await expect(page.getByText('Turn 6000 / 6000')).toBeVisible();
  });

  test('robot code in a link runs only after the visitor loads it', async ({ page }) => {
    await page.goto(`/case6#red=${side(east)}&blue=lancer&seed=1`);
    await expect(page.getByTestId('linked-robots')).toContainText('robot code for Red');
    await expect(page.locator('select').first()).toHaveValue('lancer'); // the default: not loaded yet
    await page.getByRole('button', { name: 'Load the linked robots' }).click();
    await expect(page.locator('select').first()).toHaveValue('link-red');
    await expect(page.locator('select').nth(1)).toHaveValue('lancer');
    await page.getByRole('button', { name: 'Skip to end' }).click();
    // The same game as `node case6/scripts/duel.mjs --red <east> --blue lancer --seed 1`.
    await expect(page.getByTestId('red-score')).toContainText('Red 103 ');
    await expect(page.getByTestId('blue-score')).toContainText('Blue 889 ');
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

test.describe('Case Study 6: Forest flags', () => {
  test('the arena plays a full game and a rule change restarts it', async ({ page }) => {
    const errors = [];
    page.on('pageerror', (e) => errors.push(String(e)));
    await page.goto('/case6/forest');
    await expect(page.locator('h1')).toContainText('Forest flags');
    await page.getByRole('button', { name: 'Skip to end' }).click();
    await expect(page.getByText('Round 400 / 400')).toBeVisible();
    const captures = parseInt((await page.getByTestId('red-score').textContent()).replace('Red ', ''), 10);
    expect(captures).toBeGreaterThan(0);
    await page.getByLabel('Trees seed').selectOption('every');
    await expect(page.getByText('Round 0 / 400')).toBeVisible();
    expect(errors).toEqual([]);
  });
});
