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
